#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mcp>=1.2,<2", "sounddevice", "numpy", "mlx-whisper", "webrtcvad-wheels", "kokoro-onnx", "aiohttp"]
# ///
"""Local voice MCP server for Claude Code.

One main tool, `converse`: speak a message aloud (Kokoro, or macOS `say`), then
listen on the mic until you stop talking, transcribe locally with Whisper (MLX,
Apple Silicon), and return what you said as the tool result.

With VOICE_PHONE on, the mic and speaker can instead be a phone: a small web page
(phone.html) served on localhost and reached over Tailscale streams the phone's
mic to this server and plays Claude's speech back on the phone. Speech
recognition and synthesis still run on the Mac.

Everything runs on your own devices. Nothing is sent to a cloud speech service.
stdout is the MCP channel, so all logging goes to stderr.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import queue
import secrets
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
import webrtcvad
from mcp.server.fastmcp import FastMCP

# ---- settings (override with env vars) --------------------------------------
ENGINE = os.environ.get("VOICE_TTS_ENGINE", "kokoro").lower()  # "kokoro" (natural, local) or "say" (macOS)
VOICE = os.environ.get("VOICE_TTS_VOICE", "")                 # Kokoro voice id (e.g. bf_isabella) or macOS voice name
SAY_VOICE_DEFAULT = "Daniel"
KOKORO_VOICE_DEFAULT = "af_heart"
SPEED = float(os.environ.get("VOICE_TTS_SPEED", "1.0"))       # Kokoro speed, 0.5 .. 2.0
RATE = int(os.environ.get("VOICE_TTS_RATE", "175"))           # macOS `say` words per minute
KOKORO_DIR = os.path.expanduser(os.environ.get("VOICE_KOKORO_DIR", "~/.cache/local-voice"))
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
STT_MODEL = os.environ.get("VOICE_STT_MODEL", "mlx-community/whisper-small.en-mlx")
STT_PROMPT = os.environ.get("VOICE_STT_PROMPT", "")           # words to expect, e.g. "Laravel, php artisan"
SILENCE_MS = int(os.environ.get("VOICE_SILENCE_MS", "1000"))  # pause that ends your turn
MAX_LISTEN_S = float(os.environ.get("VOICE_MAX_LISTEN_S", "120"))
START_TIMEOUT_S = float(os.environ.get("VOICE_START_TIMEOUT_S", "20"))  # wait this long for you to start
CHIME = os.environ.get("VOICE_CHIME", "tone")                # "tone", a sound file path, or "off"
MIC_IDLE_S = float(os.environ.get("VOICE_MIC_IDLE_S", "600"))  # close the mic after this long with no converse call
IDLE_LISTEN_S = float(os.environ.get("VOICE_IDLE_LISTEN_S", "300"))  # one quiet listen lasts up to this long
WAKE_WORD = os.environ.get("VOICE_WAKE_WORD", "").strip()    # e.g. "Jarvis"; empty = no wake word
END_PHRASES = [p.strip().lower() for p in
               os.environ.get("VOICE_END_PHRASES", "end voice").split(",") if p.strip()]
LANGUAGE = os.environ.get("VOICE_LANGUAGE", "en")
INPUT_DEVICE = os.environ.get("VOICE_INPUT_DEVICE", "")       # part of a mic's name; empty = system default
VAD_LEVEL = int(os.environ.get("VOICE_VAD_AGGRESSIVENESS", "2"))  # 0 (lenient) .. 3 (strict)
PHONE_MODE = {"1": "auto", "on": "auto", "true": "auto", "yes": "auto"}.get(
    os.environ.get("VOICE_PHONE", "off").strip().lower(),
    os.environ.get("VOICE_PHONE", "off").strip().lower())  # "off", "auto" (phone when connected) or "only"
PHONE_PORT = int(os.environ.get("VOICE_PHONE_PORT", "8765"))
PHONE_WAIT_S = float(os.environ.get("VOICE_PHONE_WAIT_S", "15"))  # "only" mode: wait this long for the phone
HERE = os.path.dirname(os.path.abspath(__file__))

SAMPLE_RATE = 16_000
BLOCK_MS = 30                     # webrtcvad accepts 10, 20 or 30 ms frames
BLOCK = SAMPLE_RATE * BLOCK_MS // 1000
PRE_ROLL_MS = 1000                # audio kept from before speech is detected
START_WINDOW = 10                 # look at the last 300 ms ...
START_VOICED = 4                  # ... and start once 120 ms of it is speech
MIN_SPEECH_MS = 200               # shorter than this is treated as a noise
SILENT_PEAK = 1e-4                # below this the mic is sending nothing at all

LAST_LISTEN: dict = {}           # debugging: audio and speech timeline of the last listen

mcp = FastMCP("voice")
_lock = asyncio.Lock()  # one conversation turn at a time


def log(*a):
    print("[voice]", *a, file=sys.stderr, flush=True)


# ---- speech-to-text ---------------------------------------------------------
_whisper_ready = threading.Event()


def _warm_whisper():
    try:
        import mlx_whisper
        mlx_whisper.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                               path_or_hf_repo=STT_MODEL, language=LANGUAGE)
        log("whisper ready:", STT_MODEL)
    except Exception as e:  # pragma: no cover
        log("whisper warm-up failed:", e)
    finally:
        _whisper_ready.set()


def transcribe(audio: np.ndarray) -> str:
    import mlx_whisper
    _whisper_ready.wait(timeout=600)
    # Words to expect help Whisper hear them right; written as sentences so it keeps punctuating.
    prompt = " ".join(p[:1].upper() + p[1:].rstrip(".") + "." for p in (WAKE_WORD, *END_PHRASES, STT_PROMPT) if p)
    kwargs = {"initial_prompt": prompt} if prompt else {}
    result = mlx_whisper.transcribe(audio, path_or_hf_repo=STT_MODEL, language=LANGUAGE,
                                    condition_on_previous_text=False, **kwargs)
    return (result.get("text") or "").strip()


# ---- text-to-speech ---------------------------------------------------------
_kokoro = None
_kokoro_ready = threading.Event()


def _load_kokoro():
    """Download Kokoro's model files once (about 337 MB) and load them.
    Until this finishes, speech falls back to macOS `say`."""
    global _kokoro
    try:
        import urllib.request
        from kokoro_onnx import Kokoro
        os.makedirs(KOKORO_DIR, exist_ok=True)
        for name in KOKORO_FILES:
            path = os.path.join(KOKORO_DIR, name)
            if not os.path.exists(path):
                log("downloading", name, "...")
                urllib.request.urlretrieve(KOKORO_URL + name, path + ".part")
                os.replace(path + ".part", path)
        _kokoro = Kokoro(*(os.path.join(KOKORO_DIR, n) for n in KOKORO_FILES))
        _kokoro.create("Ready.", voice=KOKORO_VOICE_DEFAULT, speed=1.0, lang="en-us")  # warm up
        log("kokoro ready")
    except Exception as e:
        log("kokoro unavailable, using macOS say:", e)
    finally:
        _kokoro_ready.set()


def _kokoro_voice(voice: str | None) -> str | None:
    """The Kokoro voice to use, or None if Kokoro isn't usable for this request."""
    if ENGINE != "kokoro" or _kokoro is None:
        return None
    voices = _kokoro.get_voices()
    for v in (voice, VOICE, KOKORO_VOICE_DEFAULT):
        if v and v in voices:
            return v
    return None


def _sentences(text: str) -> list[str]:
    import re
    parts = re.split(r"(?<=[.!?;:])\s+", text.strip())
    return [p for p in parts if p]


def _kokoro_chunks(text: str, voice: str):
    """Yield (samples, rate) sentence by sentence; the next sentence is generated
    while the current one plays."""
    lang = "en-gb" if voice.startswith("b") else "en-us"
    chunks: queue.Queue = queue.Queue()

    def produce():
        try:
            for sentence in _sentences(text):
                samples, sr = _kokoro.create(sentence, voice=voice, speed=SPEED, lang=lang)
                chunks.put((samples.astype(np.float32), sr))
        except Exception as e:
            chunks.put(e)
        finally:
            chunks.put(None)

    threading.Thread(target=produce, daemon=True).start()
    while (item := chunks.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def _say_samples(text: str, voice: str, rate: int) -> tuple[np.ndarray, int]:
    """Render macOS `say` to audio instead of the speakers (used for the phone)."""
    import tempfile
    import wave
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "say.wav")
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", path, "--file-format=WAVE",
                        "--data-format=LEI16@22050", text],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        with wave.open(path) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            return pcm.astype(np.float32) / 32768, w.getframerate()


def speak(text: str, voice: str | None, dev):
    kvoice = _kokoro_voice(voice)
    if kvoice:
        try:
            return dev.play_stream(_kokoro_chunks(text, kvoice))
        except PhoneGone:
            raise
        except Exception as e:
            log("kokoro failed, falling back to say:", e)
    say_voice = voice if voice and "_" not in voice else (VOICE if VOICE and "_" not in VOICE else SAY_VOICE_DEFAULT)
    if dev is MIC:
        subprocess.run(["say", "-v", say_voice, "-r", str(RATE), text],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        dev.play_stream([_say_samples(text, say_voice, RATE)])


def _tone_chime() -> np.ndarray:
    """Two short low notes. Generated so it stays audible when a headset drops to
    16 kHz "chat" mode, which cuts off high-pitched system sounds like Tink."""
    out = []
    for freq in (587.0, 880.0):
        t = np.arange(int(SAMPLE_RATE * 0.09)) / SAMPLE_RATE
        note = 0.25 * np.sin(2 * np.pi * freq * t)
        fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
        out.append((note * fade).astype(np.float32))
    return np.concatenate(out)


def chime(dev):
    if CHIME.lower() in ("", "off", "none", "false", "0"):
        return
    dev.play_chime()


# ---- microphone -------------------------------------------------------------
def _input_device():
    if not INPUT_DEVICE:
        return None
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and INPUT_DEVICE.lower() in d["name"].lower():
            return i
    log("VOICE_INPUT_DEVICE not found, using the default mic:", INPUT_DEVICE)
    return None


class Mic:
    """Keeps the input stream open across conversation turns.

    Opening a mic makes some headsets (e.g. wireless gaming headsets) switch their
    whole audio path into "chat" mode, dropping sound in both directions for a
    moment. So the mic is opened at the start of a turn, before anything is said,
    and kept open between turns, closing after MIC_IDLE_S of no conversation.
    """

    def __init__(self):
        self.stream = None
        self.blocks: queue.Queue[np.ndarray] = queue.Queue()
        self.last_audio = 0.0
        self.lock = threading.Lock()
        self.idle_timer: threading.Timer | None = None

    def _on_audio(self, indata, frames, t, status):
        block = indata[:, 0].copy()
        if np.abs(block).max() > 0:
            self.last_audio = time.monotonic()
        self.blocks.put(block)

    def open(self, ready_timeout: float = 3.0):
        """Open (or keep) the stream and wait until it is really delivering sound."""
        with self.lock:
            if self.idle_timer:
                self.idle_timer.cancel()
            if self.stream is None:
                self.last_audio = 0.0
                self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                             blocksize=BLOCK, device=_input_device(),
                                             callback=self._on_audio)
                self.stream.start()
                t0 = time.monotonic()
                while self.last_audio == 0.0 and time.monotonic() - t0 < ready_timeout:
                    time.sleep(0.02)
                time.sleep(0.25)  # let a mode switch settle
                log(f"mic open, ready after {time.monotonic() - t0:.2f}s")

    def drain(self):
        while not self.blocks.empty():
            self.blocks.get_nowait()

    def close_later(self):
        with self.lock:
            if self.idle_timer:
                self.idle_timer.cancel()
            self.idle_timer = threading.Timer(MIC_IDLE_S, self.close)
            self.idle_timer.daemon = True
            self.idle_timer.start()

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
                log("mic closed")

    # -- output, so the Mac and the phone can be used the same way --
    def alive(self) -> bool:
        return True

    def event(self, kind: str, **data):
        pass

    def set_state(self, state: str):
        pass

    def play_stream(self, chunks):
        stream = None
        try:
            for samples, sr in chunks:
                if stream is None:
                    stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
                    stream.start()
                stream.write(np.concatenate([samples, np.zeros(int(sr * 0.12), np.float32)]))  # short gap
        finally:
            if stream is not None:
                stream.stop()
                stream.close()

    def play_chime(self):
        if CHIME.lower() == "tone":
            sd.play(_tone_chime(), SAMPLE_RATE)
            sd.wait()
        elif os.path.exists(CHIME):
            subprocess.run(["afplay", CHIME], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)


MIC = Mic()


# ---- phone ------------------------------------------------------------------
class PhoneGone(Exception):
    """The phone disconnected in the middle of a turn."""


def phone_token() -> str:
    """Secret that the phone page must present. Created once, kept in the cache folder."""
    path = os.path.join(KOKORO_DIR, "phone-token")
    try:
        with open(path) as f:
            if tok := f.read().strip():
                return tok
    except FileNotFoundError:
        pass
    os.makedirs(KOKORO_DIR, exist_ok=True)
    tok = secrets.token_urlsafe(18)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok)
    return tok


def _tailscale_host() -> str | None:
    for cli in ("tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"):
        try:
            out = subprocess.run([cli, "status", "--json"], capture_output=True, text=True, timeout=5)
            name = json.loads(out.stdout).get("Self", {}).get("DNSName", "").rstrip(".")
            if name:
                return name
        except Exception:
            continue
    return None


class Phone:
    """Mic and speaker on a phone, through phone.html over a WebSocket.

    The page streams 16 kHz 16-bit mono mic audio as binary messages, cut here into
    the same 30 ms blocks the Mac mic produces, so `listen` works unchanged. Speech
    goes the other way as binary messages (a 4-byte sample rate, then 16-bit PCM),
    followed by {"type": "end", "id": n}; the page answers {"type": "played", "id": n}
    once it has finished playing, so listening starts after Claude stops talking.

    The server only listens on 127.0.0.1; Tailscale (`tailscale serve`) gives the
    phone an HTTPS address for it, which browsers require before allowing the mic.
    It starts on the first converse call, not when Claude Code starts, so only the
    session that's actually in voice mode holds the port, and stops on "end voice".
    """

    def __init__(self):
        self.thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.runner = None
        self.ws = None
        self.error: str | None = None
        self.fresh = False
        self.ready = threading.Event()
        self.connected = threading.Event()
        self.blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=4000)  # about 2 minutes
        self.rest = np.zeros(0, np.float32)
        self.played: dict[int, threading.Event] = {}
        self.next_id = 0
        self.state = "idle"

    # -- server --
    def start(self) -> bool:
        if self.thread and self.thread.is_alive():
            return self.error is None
        self.error, self.fresh = None, True
        self.ready.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.ready.wait(10)
        return self.error is None

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._serve())
        except Exception as e:
            self.error = str(e)
            log("phone page failed to start:", e)
            self.ready.set()
            self.loop.close()
            return
        self.ready.set()
        self.loop.run_forever()
        self.loop.run_until_complete(self.runner.cleanup())
        self.loop.close()
        log("phone page stopped")

    async def _serve(self):
        from aiohttp import web
        app = web.Application()
        app.router.add_get("/", self._index)
        app.router.add_get("/ws", self._socket)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        try:
            await web.TCPSite(self.runner, "127.0.0.1", PHONE_PORT).start()
        except Exception:
            await self.runner.cleanup()
            raise
        log(f"phone page on http://127.0.0.1:{PHONE_PORT}")

    async def _index(self, request):
        from aiohttp import web
        return web.FileResponse(os.path.join(HERE, "phone.html"), headers={"Cache-Control": "no-store"})

    async def _socket(self, request):
        from aiohttp import WSMsgType, web
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)
        try:
            hello = await ws.receive(timeout=10)
            token = json.loads(hello.data).get("token", "") if hello.type == WSMsgType.TEXT else ""
        except Exception:
            token = ""
        if not hmac.compare_digest(str(token).encode(), phone_token().encode()):
            log("phone page rejected: wrong link")
            await ws.send_json({"type": "denied"})
            await ws.close()
            return ws

        old, self.ws = self.ws, ws  # the newest page wins
        if old is not None:
            await old.close(message=b"replaced")
        self.rest = np.zeros(0, np.float32)
        self.connected.set()
        log("phone connected")
        await ws.send_json({"type": "status", "state": self.state})
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    self._on_audio(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get("type") == "played" and (ev := self.played.get(data.get("id"))):
                        ev.set()
        finally:
            if self.ws is ws:
                self.ws = None
                self.connected.clear()
                for ev in self.played.values():
                    ev.set()
                log("phone disconnected")
        return ws

    def _on_audio(self, data: bytes):
        pcm = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
        buf = np.concatenate([self.rest, pcm])
        n = len(buf) // BLOCK
        for i in range(n):
            block = buf[i * BLOCK:(i + 1) * BLOCK]
            if self.blocks.full():
                try:
                    self.blocks.get_nowait()
                except queue.Empty:
                    pass
            self.blocks.put_nowait(block)
        self.rest = buf[n * BLOCK:]

    def _send(self, payload):
        ws, loop = self.ws, self.loop
        if ws is None or loop is None:
            raise PhoneGone()
        coro = ws.send_bytes(payload) if isinstance(payload, bytes) else ws.send_json(payload)
        try:
            asyncio.run_coroutine_threadsafe(coro, loop).result(10)
        except Exception as e:
            raise PhoneGone() from e

    def stop(self):
        if self.loop and self.thread and self.thread.is_alive():
            if self.ws is not None:
                try:
                    asyncio.run_coroutine_threadsafe(self.ws.close(), self.loop).result(3)
                except Exception:
                    pass
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(5)

    # -- same interface as Mic --
    def alive(self) -> bool:
        return self.connected.is_set()

    def event(self, kind: str, **data):
        """Fire-and-forget message to the page (transcript lines, status)."""
        ws, loop = self.ws, self.loop
        if ws is not None and loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(ws.send_json({"type": kind, **data}), loop)
            fut.add_done_callback(lambda f: f.exception())  # don't warn about a closed socket

    def set_state(self, state: str):
        self.state = state
        self.event("status", state=state)

    def open(self):
        if not self.alive():
            raise PhoneGone()

    def drain(self):
        while not self.blocks.empty():
            self.blocks.get_nowait()

    def close_later(self):
        pass

    def close(self):
        pass

    def play_stream(self, chunks):
        seconds = 0.0
        for samples, sr in chunks:
            samples = np.concatenate([samples, np.zeros(int(sr * 0.12), np.float32)])
            pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
            self._send(struct.pack("<I", int(sr)) + pcm)
            seconds += len(samples) / sr
        self.next_id += 1
        pid, done = self.next_id, threading.Event()
        self.played[pid] = done
        try:
            self._send({"type": "end", "id": pid})
            done.wait(seconds + 5)
        finally:
            self.played.pop(pid, None)
        if not self.alive():
            raise PhoneGone()

    def play_chime(self):
        self.play_stream([(_tone_chime(), SAMPLE_RATE)])


PHONE = Phone()


def listen(src, max_s: float, start_timeout_s: float, silence_ms: int, ring: bool = True):
    """Chime, then record until the speaker pauses for `silence_ms`.

    Returns (audio, status), status being "ok", "no_speech", "silent_mic" or "gone"
    (the phone disconnected). `src` is MIC or PHONE, already open. Speech is
    detected with WebRTC's voice activity detector rather than loudness, and up
    to a second of audio from before speech was detected is kept, so words said
    on the chime aren't lost.
    """
    vad = webrtcvad.Vad(VAD_LEVEL)
    pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_MS // BLOCK_MS)
    recent: deque[bool] = deque(maxlen=START_WINDOW)
    frames: list[np.ndarray] = []
    started, silent_ms, speech_ms, peak = False, 0, 0, 0.0
    everything: list[np.ndarray] = []
    timeline: list[str] = []

    src.drain()  # drop anything recorded while we were speaking
    if ring:
        chime(src)
    chime_blocks = src.blocks.qsize()  # audio captured while the chime played
    t0 = time.monotonic()
    n = 0
    while True:
        elapsed = time.monotonic() - t0
        if elapsed > (max_s if started else start_timeout_s):
            break
        try:
            block = src.blocks.get(timeout=0.5)
        except queue.Empty:
            if not src.alive():
                return None, "gone"
            continue
        n += 1
        everything.append(block)
        peak = max(peak, float(np.abs(block).max()))
        pcm = (np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes()
        voiced = len(block) == BLOCK and vad.is_speech(pcm, SAMPLE_RATE)
        timeline.append("c" if n <= chime_blocks else ("#" if voiced else "."))

        if not started:
            pre_roll.append(block)
            if n <= chime_blocks:  # keep it, but don't let the chime itself count as speech
                continue
            recent.append(voiced)
            if sum(recent) >= START_VOICED:
                started = True
                frames.extend(pre_roll)
                speech_ms = sum(recent) * BLOCK_MS
            continue

        frames.append(block)
        if voiced:
            silent_ms = 0
            speech_ms += BLOCK_MS
        else:
            silent_ms += BLOCK_MS
        if silent_ms >= silence_ms:
            break

    LAST_LISTEN.update(audio=np.concatenate(everything) if everything else None,
                       timeline="".join(timeline), started=started, speech_ms=speech_ms,
                       peak=peak, seconds=round(time.monotonic() - t0, 2))
    log("listen:", "".join(timeline))
    if not started:
        return None, ("silent_mic" if peak < SILENT_PEAK else "no_speech")
    if speech_ms < MIN_SPEECH_MS:
        return None, "no_speech"
    return np.concatenate(frames), "ok"


# ---- MCP tools --------------------------------------------------------------
def _words(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9']+", text.lower())


def _is_end(text: str) -> bool:
    """True when an end phrase is (nearly) the whole utterance, as whole words,
    so "fix the backend voice handler" doesn't end voice mode."""
    words = _words(text)
    padded = " " + " ".join(words) + " "
    for phrase in END_PHRASES:
        pw = _words(phrase)
        if pw and f" {' '.join(pw)} " in padded and len(words) <= len(pw) + 3:
            return True
    return False


def _strip_wake_word(text: str) -> str | None:
    """Text after the wake word if it's said near the start ("Jarvis, ...", "hey Jarvis ..."), else None."""
    if not WAKE_WORD:
        return text
    wake = _words(WAKE_WORD)
    words = text.split()
    norm = [("".join(_words(w)) or "") for w in words]
    for i in range(0, min(3, len(norm))):
        if norm[i:i + len(wake)] == wake:
            return " ".join(words[i + len(wake):]).lstrip(" ,.!?") or ""
    return None


END_RESULT = ("(The user said \"end voice\". Voice mode is over: say a very short goodbye with "
              "wait_for_response=false, then continue in text only. Don't call converse again "
              "unless the user asks for voice mode.)")
KEEP_LISTENING = ("(No reply yet. Voice mode stays on until the user says \"end voice\". Call converse "
                  "with an empty message to keep listening quietly. Don't speak or re-ask.)")
NO_PHONE = ("(The phone isn't connected, so nothing was said or heard. VOICE_PHONE is \"only\", so the Mac's "
            "mic and speakers aren't used. Tell the user in text to open the local-voice page on their phone "
            "(the phone_link tool gives the link), then call converse with an empty message to keep waiting.)")


async def _pick_device(quiet: bool, wait: float | None = None):
    """MIC or PHONE for this turn, or None when only the phone may be used and it isn't there."""
    if PHONE_MODE not in ("auto", "only"):
        return MIC
    loop = asyncio.get_running_loop()
    if not await loop.run_in_executor(None, PHONE.start):
        return None if PHONE_MODE == "only" else MIC  # port taken, e.g. by another session
    if PHONE.alive():
        return PHONE
    if wait is None:
        if PHONE_MODE == "only":
            wait = IDLE_LISTEN_S if quiet else PHONE_WAIT_S
        else:
            wait = 4.0 if PHONE.fresh else 0.0  # give an open page time to reconnect
    PHONE.fresh = False
    if wait > 0 and await loop.run_in_executor(None, PHONE.connected.wait, wait):
        return PHONE
    return None if PHONE_MODE == "only" else MIC


@mcp.tool()
async def converse(message: str = "", wait_for_response: bool = True,
                   listen_duration_max: float | None = None,
                   voice: str | None = None) -> str:
    """Speak `message` aloud to the user and, by default, listen for their spoken reply.

    The reply comes back as this tool's result: treat it as the user's next message
    and act on it. Keep spoken messages short and conversational (no markdown, code
    or long lists; summarise instead). Ask one thing at a time.

    Voice mode stays on until the user says "end voice". Call with an empty message
    to keep listening quietly (no speech, no chime) while waiting for the user; when
    a wake word is configured, a quiet listen only responds to speech that starts
    with it. Set wait_for_response=false to narrate progress without listening.
    When the user's phone is connected (VOICE_PHONE), it is used as mic and speaker.
    """
    async with _lock:
        loop = asyncio.get_running_loop()
        quiet = not message.strip()
        dev = await _pick_device(quiet)
        if dev is None:
            return KEEP_LISTENING if quiet else NO_PHONE
        try:
            if wait_for_response:  # open the mic first, so any headset mode switch happens now
                await loop.run_in_executor(None, dev.open)
            if not quiet:
                dev.event("claude", text=message)
                dev.set_state("speaking")
                await loop.run_in_executor(None, speak, message, voice, dev)
            if not wait_for_response:
                dev.set_state("working")
                return "Spoken."

            deadline = time.monotonic() + (IDLE_LISTEN_S if quiet else START_TIMEOUT_S)
            ring = not quiet
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return KEEP_LISTENING
                dev.set_state("listening")
                audio, status = await loop.run_in_executor(
                    None, listen, dev, listen_duration_max or MAX_LISTEN_S, remaining, SILENCE_MS, ring)
                ring = False
                if status == "gone":  # the phone went away mid-listen (screen locked, network)
                    nxt = await _pick_device(True, wait=min(remaining, 4.0 if PHONE_MODE == "auto" else remaining))
                    if nxt is None:
                        return KEEP_LISTENING
                    if nxt is not dev:
                        log("switching to", "phone" if nxt is PHONE else "Mac mic")
                        dev = nxt
                        await loop.run_in_executor(None, dev.open)
                    continue
                if status == "silent_mic":
                    if not quiet:
                        await loop.run_in_executor(
                            None, speak, "I can't hear anything from your microphone. It may be muted.", voice, dev)
                    return ("(No reply: the microphone is sending complete silence, so it's probably muted, "
                            "asleep or disconnected. Tell the user in text, then call converse with an empty "
                            "message to keep listening.)")
                if audio is None:
                    continue  # a noise, not speech: keep listening until the deadline
                dev.set_state("thinking")
                text = await loop.run_in_executor(None, transcribe, audio)
                log("heard:", text)
                if not any(ch.isalnum() for ch in text):  # e.g. "!" from a cough or breath
                    continue
                if _is_end(text):
                    dev.event("you", text=text)
                    dev.set_state("ended")
                    MIC.close()
                    await loop.run_in_executor(None, PHONE.stop)  # free the port for other sessions
                    return END_RESULT
                if quiet and WAKE_WORD:
                    rest = _strip_wake_word(text)
                    if rest is None:
                        log("ignored (no wake word):", text)
                        continue
                    dev.event("you", text=text)
                    if not rest.strip():
                        return (f"(The user said the wake word \"{WAKE_WORD}\" on its own. Reply with a "
                                "short acknowledgement like \"Yes?\" and listen for their request.)")
                    text = rest
                else:
                    dev.event("you", text=text)
                dev.set_state("working")
                return f"User said: {text}"
        except PhoneGone:
            return ("(The phone disconnected during this turn, so the user may not have heard it. Call "
                    "converse with an empty message to keep listening; it reconnects when the page is open again.)")
        except Exception as e:
            MIC.close()
            return (f"Microphone error: {e}. The app running Claude Code may need "
                    "microphone permission (System Settings > Privacy & Security > Microphone).")
        finally:
            if wait_for_response and MIC.stream is not None:
                MIC.close_later()


@mcp.tool()
async def phone_link() -> str:
    """The link the user opens on their phone to talk to Claude through it, plus setup steps.

    Show the link to the user as is; it contains their private access key."""
    if PHONE_MODE not in ("auto", "only"):
        return ("Phone mode is off. Add \"VOICE_PHONE\": \"auto\" to the env block of ~/.claude/settings.json, "
                "start a new Claude Code session, and ask again.")
    loop = asyncio.get_running_loop()
    if not await loop.run_in_executor(None, PHONE.start):
        return (f"The phone page couldn't start on port {PHONE_PORT} ({PHONE.error}). Another Claude Code "
                "session is probably in voice mode: say \"end voice\" there first, or set VOICE_PHONE_PORT.")
    token = phone_token()
    host = await loop.run_in_executor(None, _tailscale_host)
    lines = []
    if host:
        lines.append(f"Phone link: https://{host}/#{token}")
    else:
        lines.append(f"Phone link: https://<this-mac>.<your-tailnet>.ts.net/#{token}")
        lines.append("Tailscale isn't installed or running on this Mac. Install it on the Mac and the phone "
                     "(https://tailscale.com/download), sign in to the same account on both, and enable "
                     "HTTPS certificates in the Tailscale admin console (DNS page).")
    lines.append(f"One-time setup on the Mac (it's remembered): tailscale serve --bg {PHONE_PORT}")
    lines.append("Open the link in Safari on the phone, tap Start and allow the microphone. "
                 "Add it to the Home Screen to keep it handy.")
    lines.append("Phone connected right now: " + ("yes" if PHONE.alive() else "no"))
    return "\n".join(lines)


@mcp.tool()
async def list_voices() -> str:
    """List the voices available for `converse(voice=...)`."""
    if ENGINE == "kokoro" and _kokoro is not None:
        return ("Kokoro voices (a = US, b = UK, f = female, m = male):\n"
                + ", ".join(v for v in _kokoro.get_voices() if v[:1] in "ab"))
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return "\n".join(l for l in out.splitlines() if "en_" in l)


if __name__ == "__main__":
    threading.Thread(target=_warm_whisper, daemon=True).start()
    if ENGINE == "kokoro":
        threading.Thread(target=_load_kokoro, daemon=True).start()
    mcp.run()
