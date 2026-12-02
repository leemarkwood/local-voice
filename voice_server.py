#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mcp>=1.2,<2", "sounddevice", "numpy", "mlx-whisper"]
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
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from mcp.server.fastmcp import FastMCP

# ---- settings (override with env vars in the MCP config) -------------------
VOICE = os.environ.get("VOICE_TTS_VOICE", "Daniel")          # `say -v '?'` lists voices
RATE = int(os.environ.get("VOICE_TTS_RATE", "190"))           # words per minute
STT_MODEL = os.environ.get("VOICE_STT_MODEL", "mlx-community/whisper-large-v3-turbo")
SILENCE_MS = int(os.environ.get("VOICE_SILENCE_MS", "1500"))  # pause that ends your turn
MAX_LISTEN_S = float(os.environ.get("VOICE_MAX_LISTEN_S", "120"))
START_TIMEOUT_S = float(os.environ.get("VOICE_START_TIMEOUT_S", "20"))  # wait this long for you to start
CHIME = os.environ.get("VOICE_CHIME", "/System/Library/Sounds/Tink.aiff")
LANGUAGE = os.environ.get("VOICE_LANGUAGE", "en")

SAMPLE_RATE = 16_000
BLOCK_MS = 30
BLOCK = SAMPLE_RATE * BLOCK_MS // 1000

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
    result = mlx_whisper.transcribe(audio, path_or_hf_repo=STT_MODEL, language=LANGUAGE,
                                    condition_on_previous_text=False)
    return (result.get("text") or "").strip()


# ---- text-to-speech ---------------------------------------------------------
def speak(text: str, voice: str | None = None, rate: int | None = None):
    subprocess.run(["say", "-v", voice or VOICE, "-r", str(rate or RATE), text],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def chime():
    if CHIME and os.path.exists(CHIME):
        subprocess.run(["afplay", CHIME], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


# ---- recording with simple energy-based voice activity detection ------------
def record(max_s: float, start_timeout_s: float, silence_ms: int) -> np.ndarray | None:
    """Record until the speaker pauses for `silence_ms`. None if nobody spoke."""
    frames: list[np.ndarray] = []
    noise: list[float] = []
    started = False
    silent_ms = 0
    t0 = time.monotonic()
    pre_roll: list[np.ndarray] = []  # keep a little audio from before speech starts

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=BLOCK) as stream:
        while True:
            block, _ = stream.read(BLOCK)
            block = block[:, 0].copy()
            rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
            elapsed = time.monotonic() - t0

            if elapsed < 0.3:  # first 300 ms: measure room noise
                noise.append(rms)
                continue
            floor = float(np.median(noise)) if noise else 0.003
            threshold = max(floor * 3.0, 0.01)
            loud = rms > threshold

            if not started:
                pre_roll.append(block)
                pre_roll = pre_roll[-10:]
                if loud:
                    started = True
                    frames.extend(pre_roll)
                elif elapsed > start_timeout_s:
                    return None
                continue

            frames.append(block)
            silent_ms = 0 if loud else silent_ms + BLOCK_MS
            if silent_ms >= silence_ms or elapsed >= max_s:
                break

    audio = np.concatenate(frames)
    return audio if len(audio) > SAMPLE_RATE * 0.4 else None


# ---- MCP tools --------------------------------------------------------------
@mcp.tool()
async def converse(message: str, wait_for_response: bool = True,
                   listen_duration_max: float | None = None,
                   voice: str | None = None) -> str:
    """Speak `message` aloud to the user and, by default, listen for their spoken reply.

    The reply comes back as this tool's result: treat it as the user's next message
    and act on it. Keep spoken messages short and conversational (no markdown, code
    or long lists; summarise instead). Ask one thing at a time.

    Set wait_for_response=false to narrate progress without listening.
    If the user says something like "stop voice mode" or "goodbye", end the
    conversation and go back to text.
    """
    async with _lock:
        loop = asyncio.get_running_loop()
        if message:
            await loop.run_in_executor(None, speak, message, voice, None)
        if not wait_for_response:
            return "Spoken."
        await loop.run_in_executor(None, chime)
        try:
            audio = await loop.run_in_executor(
                None, record, listen_duration_max or MAX_LISTEN_S, START_TIMEOUT_S, SILENCE_MS)
        except Exception as e:
            return (f"Microphone error: {e}. The app running Claude Code may need "
                    "microphone permission (System Settings > Privacy & Security > Microphone).")
        if audio is None:
            return "(no response: the user didn't say anything)"
        text = await loop.run_in_executor(None, transcribe, audio)
        log("heard:", text)
        return f"User said: {text}" if text else "(no response: speech was not understood)"


@mcp.tool()
async def list_voices() -> str:
    """List the macOS voices available for `converse(voice=...)`."""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return "\n".join(l for l in out.splitlines() if "en_" in l)


if __name__ == "__main__":
    threading.Thread(target=_warm_whisper, daemon=True).start()
    mcp.run()
