#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mcp>=1.2,<2", "sounddevice", "numpy", "mlx-whisper", "webrtcvad-wheels", "kokoro-onnx"]
# ///
"""Local voice MCP server for Claude Code.

One main tool, `converse`: speak a message aloud (macOS `say`), then listen on
the mic until you stop talking, transcribe locally with Whisper (MLX, Apple
Silicon), and return what you said as the tool result.

Everything runs on-device. Nothing is sent to a cloud speech service.
stdout is the MCP channel, so all logging goes to stderr.
"""
from __future__ import annotations

import asyncio
import os
import queue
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
    prompt = ", ".join(p for p in (WAKE_WORD, STT_PROMPT) if p)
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


def _speak_kokoro(text: str, voice: str):
    """Generate sentence by sentence and start playing as soon as the first is ready."""
    lang = "en-gb" if voice.startswith("b") else "en-us"
    chunks: queue.Queue = queue.Queue()

    def produce():
        try:
            for sentence in _sentences(text):
                samples, sr = _kokoro.create(sentence, voice=voice, speed=SPEED, lang=lang)
                chunks.put((samples.astype(np.float32), sr))
        finally:
            chunks.put(None)

    threading.Thread(target=produce, daemon=True).start()
    stream = None
    try:
        while (item := chunks.get()) is not None:
            samples, sr = item
            if stream is None:
                stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
                stream.start()
            stream.write(np.concatenate([samples, np.zeros(int(sr * 0.12), np.float32)]))  # short gap
    finally:
        if stream is not None:
            stream.stop()
            stream.close()


def speak(text: str, voice: str | None = None, rate: int | None = None):
    kvoice = _kokoro_voice(voice)
    if kvoice:
        try:
            return _speak_kokoro(text, kvoice)
        except Exception as e:
            log("kokoro failed, falling back to say:", e)
    say_voice = voice if voice and "_" not in voice else (VOICE if VOICE and "_" not in VOICE else SAY_VOICE_DEFAULT)
    subprocess.run(["say", "-v", say_voice, "-r", str(rate or RATE), text],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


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


def chime():
    if CHIME.lower() in ("", "off", "none", "false", "0"):
        return
    if CHIME.lower() == "tone":
        sd.play(_tone_chime(), SAMPLE_RATE)
        sd.wait()
    elif os.path.exists(CHIME):
        subprocess.run(["afplay", CHIME], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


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


MIC = Mic()


def listen(max_s: float, start_timeout_s: float, silence_ms: int, ring: bool = True):
    """Chime, then record until the speaker pauses for `silence_ms`.

    Returns (audio, status), status being "ok", "no_speech" or "silent_mic".
    Expects MIC to be open already. Speech is detected with WebRTC's voice
    activity detector rather than loudness, and up to a second of audio from
    before speech was detected is kept, so words said on the chime aren't lost.
    """
    vad = webrtcvad.Vad(VAD_LEVEL)
    pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_MS // BLOCK_MS)
    recent: deque[bool] = deque(maxlen=START_WINDOW)
    frames: list[np.ndarray] = []
    started, silent_ms, speech_ms, peak = False, 0, 0, 0.0
    everything: list[np.ndarray] = []
    timeline: list[str] = []

    MIC.drain()  # drop anything recorded while we were speaking
    if ring:
        chime()
    chime_blocks = MIC.blocks.qsize()  # audio captured while the chime played
    t0 = time.monotonic()
    n = 0
    while True:
        elapsed = time.monotonic() - t0
        if elapsed > (max_s if started else start_timeout_s):
            break
        try:
            block = MIC.blocks.get(timeout=0.5)
        except queue.Empty:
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
    """
    async with _lock:
        loop = asyncio.get_running_loop()
        quiet = not message.strip()
        try:
            if wait_for_response:  # open the mic first, so any headset mode switch happens now
                await loop.run_in_executor(None, MIC.open)
            if not quiet:
                await loop.run_in_executor(None, speak, message, voice, None)
            if not wait_for_response:
                return "Spoken."

            deadline = time.monotonic() + (IDLE_LISTEN_S if quiet else START_TIMEOUT_S)
            ring = not quiet
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return KEEP_LISTENING
                audio, status = await loop.run_in_executor(
                    None, listen, listen_duration_max or MAX_LISTEN_S, remaining, SILENCE_MS, ring)
                ring = False
                if status == "silent_mic":
                    if not quiet:
                        await loop.run_in_executor(
                            None, speak, "I can't hear anything from your microphone. It may be muted.", voice, None)
                    return ("(No reply: the microphone is sending complete silence, so it's probably muted, "
                            "asleep or disconnected. Tell the user in text, then call converse with an empty "
                            "message to keep listening.)")
                if audio is None:
                    continue  # a noise, not speech: keep listening until the deadline
                text = await loop.run_in_executor(None, transcribe, audio)
                log("heard:", text)
                if not any(ch.isalnum() for ch in text):  # e.g. "!" from a cough or breath
                    continue
                if _is_end(text):
                    MIC.close()
                    return END_RESULT
                if quiet and WAKE_WORD:
                    rest = _strip_wake_word(text)
                    if rest is None:
                        log("ignored (no wake word):", text)
                        continue
                    if not rest.strip():
                        return (f"(The user said the wake word \"{WAKE_WORD}\" on its own. Reply with a "
                                "short acknowledgement like \"Yes?\" and listen for their request.)")
                    text = rest
                return f"User said: {text}"
        except Exception as e:
            MIC.close()
            return (f"Microphone error: {e}. The app running Claude Code may need "
                    "microphone permission (System Settings > Privacy & Security > Microphone).")
        finally:
            if wait_for_response and MIC.stream is not None:
                MIC.close_later()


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
