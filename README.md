# local-voice

**Hands-free voice conversations with Claude Code, running entirely on your Mac.**

Claude speaks to you, listens for your reply, and keeps the conversation going while it works:
it tells you what it's about to do, does it, reads back what it did, and waits for your answer.

```
You:    /converse
Claude: 🔊 "Hi, what are we working on?"          *chime*
You:    🎙 "Add a dark mode toggle to the settings page."
Claude: 🔊 "On it. I'll update the settings component and the theme file."
        …edits files, runs tests…
Claude: 🔊 "Done. The toggle is in, and all 42 tests pass. Want me to commit it?"
You:    🎙 "Yes, then end voice."
```

It's a small local [MCP](https://modelcontextprotocol.io) server in Python, inspired
by [VoiceMode](https://github.com/mbailey/voicemode).

## Features

- **Fully local and private.** Speech recognition runs on-device with
  [Whisper](https://github.com/openai/whisper) on Apple Silicon (via [MLX](https://github.com/ml-explore/mlx)).
  Speech uses [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), a natural-sounding neural voice that also
  runs on your Mac. No audio or text goes to any cloud speech service and no API keys are needed.
- **Natural turn-taking.** A chime tells you it's listening; a short pause ends your turn.
- **Always on until you say "end voice".** Silence never ends voice mode; Claude just keeps listening quietly.
- **Optional wake word.** While Claude is idle, it can ignore everything that doesn't start with your
  wake word, so talking to someone else or a call in the background isn't taken as an instruction.
- **Talk from your phone.** Use your phone as the mic and speaker, from anywhere, while Claude Code
  keeps running on your Mac. Speech recognition and the voice still run on your Mac.
- **`/converse` command** that puts Claude Code into voice mode: short spoken replies, progress
  updates before long tasks, and spoken questions when it needs a decision.
- **Zero setup for dependencies.** [`uv`](https://docs.astral.sh/uv/) installs everything on first run,
  and the Whisper (about 500 MB) and Kokoro (about 340 MB) models download automatically on first run.
  Until Kokoro is ready, it speaks with the built-in macOS voice.

## Requirements

- macOS on Apple Silicon (M1 or later)
- [Claude Code](https://claude.com/claude-code)
- [`uv`](https://docs.astral.sh/uv/): `brew install uv`
- A microphone (a headset works best, so Claude doesn't hear itself)

## Install

### As a Claude Code plugin (recommended)

Inside Claude Code, run:

```
/plugin marketplace add leemarkwood/local-voice
/plugin install local-voice@local-voice
```

Or from a terminal:

```bash
claude plugin marketplace add leemarkwood/local-voice && claude plugin install local-voice@local-voice
```

This adds the `voice` MCP server and the `/converse` command (also available as `/local-voice:converse`).
To update later, run `claude plugin update local-voice@local-voice`.

### Manually

```bash
git clone https://github.com/leemarkwood/local-voice.git ~/local-voice
```

```bash
claude mcp add --scope user voice -- uv run --script ~/local-voice/voice_server.py
```

```bash
mkdir -p ~/.claude/commands && cp ~/local-voice/commands/converse.md ~/.claude/commands/
```

### Then

Start a **new** Claude Code session and type `/converse`. The first time, macOS asks for microphone
access for the app running Claude Code (Terminal, iTerm, the Claude app, …). Allow it.

> The first reply of each session can take a few seconds while Whisper loads.

Voice mode stays on until you say **"end voice"**. If you go quiet, Claude keeps listening without
speaking or chiming. To set a wake word, add `"VOICE_WAKE_WORD": "Jarvis"` (or any word) to the `env`
block of `~/.claude/settings.json`; then, while Claude is idle, start with "Jarvis, …". Answers to
Claude's own questions never need the wake word.

## Talk from your phone

Your phone can be the mic and speaker. Open a page in Safari, and Claude Code, Whisper and Kokoro keep
running on your Mac. The page streams your phone's mic to the Mac and plays Claude's replies on the phone.
It works anywhere your phone has internet, through [Tailscale](https://tailscale.com), a free private
network between your own devices. Nothing is opened to the public internet.

**One-time setup**

1. Install Tailscale on the Mac and the phone ([download](https://tailscale.com/download)) and sign in
   to the same account on both.
2. In the Tailscale admin console, open **DNS** and turn on **MagicDNS** and **HTTPS Certificates**.
   Phones only allow a web page to use the mic over HTTPS.
3. On the Mac, run this once (Tailscale remembers it):
   ```bash
   tailscale serve --bg 8765
   ```
4. Add `"VOICE_PHONE": "auto"` to the `env` block of `~/.claude/settings.json` and start a new Claude Code session.
5. Type `/phone` (or `/local-voice:phone`). Claude replies with your private link. Open it in Safari on the
   phone, tap **Start**, allow the microphone, and add it to your Home Screen.

**Using it:** keep a Claude Code session open on your Mac, and keep the Mac awake. Start voice mode with
`/converse`, from the Mac or from your phone through Remote Control in the Claude app. The page connects on its own,
shows the conversation, and says whether Claude is speaking, listening or working.

- With `VOICE_PHONE=auto`, voice uses the phone whenever the page is connected, and the Mac's mic and
  speakers otherwise. With `VOICE_PHONE=only`, it never uses the Mac's mic or speakers. Use that when you're
  away, so the Mac doesn't talk to an empty room.
- Keep the page in front with the screen on, since a locked phone pauses the page. The page asks to keep
  the screen awake. After the phone locks, tap **Resume**.
- Headphones work best. Without them, the phone's echo cancellation keeps Claude from hearing itself.
- The link contains a private key, so treat it like a password. To revoke it, delete
  `~/.cache/local-voice/phone-token` and ask for a new link.
- Only the Claude Code session that's in voice mode serves the page. When you say "end voice" it lets go,
  so voice mode in another session can take over.

## How it works

The server exposes one main tool to Claude:

| Tool | What it does |
|---|---|
| `converse(message, wait_for_response=true, listen_duration_max, voice)` | Speaks `message`, plays a chime, records until you pause, transcribes, and returns what you said |
| `phone_link()` | Starts the phone page and returns your private link to it, plus setup steps |
| `list_voices()` | Lists the voices you can use |

Called with an empty message, `converse` listens quietly (no speech, no chime) for up to
`VOICE_IDLE_LISTEN_S` seconds and only accepts speech that starts with the wake word, if one is set.
Saying "end voice" at any point ends voice mode and closes the mic.

Claude treats whatever `converse` returns as your next message. With `wait_for_response=false`, it
speaks without listening, which is useful for "I'm starting the build now" updates.

## Settings

These are environment variables. **With the plugin**, add them to the `env` block of
`~/.claude/settings.json` and start a new session:

```json
{ "env": { "VOICE_TTS_VOICE": "Samantha", "VOICE_SILENCE_MS": "2000" } }
```

**With a manual install**, pass them when adding the server:

```bash
claude mcp add --scope user voice -e VOICE_TTS_VOICE=Samantha -e VOICE_SILENCE_MS=2000 -- uv run --script ~/local-voice/voice_server.py
```

| Variable | Default | What it does |
|---|---|---|
| `VOICE_TTS_ENGINE` | `kokoro` | `kokoro` (natural neural voice) or `say` (built-in macOS voices) |
| `VOICE_TTS_VOICE` | `af_heart` / `Daniel` | Voice for the engine. Kokoro: `af_heart`, `af_bella`, `bf_emma`, `bf_isabella`, `am_michael`, `bm_george`, … (`a` = US, `b` = UK, `f`/`m` = female/male). macOS: run `say -v '?'` |
| `VOICE_TTS_SPEED` | `1.0` | Kokoro speaking speed (0.5–2.0) |
| `VOICE_TTS_RATE` | `175` | macOS `say` speaking rate in words per minute |
| `VOICE_SILENCE_MS` | `1000` | How long a pause ends your turn (ms). `700` feels snappy |
| `VOICE_START_TIMEOUT_S` | `20` | How long to wait for you to start talking |
| `VOICE_MAX_LISTEN_S` | `120` | Longest single reply (seconds) |
| `VOICE_STT_MODEL` | `mlx-community/whisper-small.en-mlx` | Whisper model. `mlx-community/whisper-large-v3-turbo` handles accents and other languages better but is about 3× slower |
| `VOICE_STT_PROMPT` | (none) | Words to expect, to help with names and jargon, e.g. `Laravel, php artisan, Website Platform` |
| `VOICE_LANGUAGE` | `en` | Language you speak (use a multilingual model for anything other than English) |
| `VOICE_INPUT_DEVICE` | system default | Part of a mic's name, e.g. `MacBook` or `Arctis` |
| `VOICE_VAD_AGGRESSIVENESS` | `2` | Speech detector strictness, `0` (lenient) to `3` (strict). Raise it in noisy rooms |
| `VOICE_WAKE_WORD` | (none) | While Claude is idle, only respond to speech starting with this word, e.g. `Jarvis` |
| `VOICE_END_PHRASES` | `end voice` | Comma-separated phrases that end voice mode |
| `VOICE_IDLE_LISTEN_S` | `300` | Length of one quiet listen before Claude starts another |
| `VOICE_MIC_IDLE_S` | `600` | Close the mic if Claude hasn't listened for this long, e.g. during a long task (see below) |
| `VOICE_PHONE` | `off` | `auto` uses your phone as mic and speaker when its page is connected; `only` never uses the Mac's (see [Talk from your phone](#talk-from-your-phone)) |
| `VOICE_PHONE_PORT` | `8765` | Local port of the phone page (`tailscale serve` must point to it) |
| `VOICE_PHONE_WAIT_S` | `15` | With `only`, how long Claude waits for the phone before telling you it isn't connected |
| `VOICE_CHIME` | `tone` | Sound when listening starts: `tone`, a sound file path, or `off` |

**Using the macOS voices instead:** set `VOICE_TTS_ENGINE=say`. The "Premium" and "Enhanced" macOS voices sound far more natural than the standard ones. Download them in
System Settings → Accessibility → Spoken Content → System voice → Manage Voices, then set
`VOICE_TTS_VOICE` to the voice's name.

## Troubleshooting

- **It doesn't hear me.** Check System Settings → Privacy & Security → Microphone for the app running
  Claude Code, and that the right input device is selected in System Settings → Sound.
- **It cuts me off.** Raise `VOICE_SILENCE_MS` (try `1500`), or lower `VOICE_VAD_AGGRESSIVENESS` to `1`.
- **It mishears names or technical words.** List them in `VOICE_STT_PROMPT`, or try the larger
  `mlx-community/whisper-large-v3-turbo` model.
- **It says your microphone seems muted.** The mic is sending pure silence: check the mute button
  on your headset, or System Settings → Sound → Input.
- **Bluetooth headsets sound like a phone call while voice mode is on.** macOS switches Bluetooth
  headphones to a low-quality call mode whenever their mic is in use. For full quality, set
  `VOICE_INPUT_DEVICE` to another mic (e.g. `MacBook`), or connect the headset by cable or USB dongle.
- **Wireless or USB gaming headsets** switch into a lower-quality "chat" mode when a mic is opened.
  local-voice opens the mic before it speaks and keeps it open between turns, so this switch doesn't
  swallow the chime or your first words. While it's open you'll see the orange mic indicator, and it
  closes when you say "end voice", or after `VOICE_MIC_IDLE_S` seconds without a turn.
- **It keeps listening after I stop.** Background noise is being read as speech. Use a headset or move somewhere quieter.
- **The phone page says "Waiting for voice mode on your Mac".** Start voice mode with `/converse`. If it
  still doesn't connect, check `tailscale serve status` on the Mac, and that both devices show as connected in Tailscale.
- **The phone page can't use the microphone.** Open it through the `https://…ts.net` link, not an IP
  address, and allow the mic in Settings → Apps → Safari → Microphone.
- **`voice` shows "Failed to connect".** Run `claude mcp list` and check that the path to
  `voice_server.py` is correct. Start the server by hand to see errors:
  `uv run --script ~/local-voice/voice_server.py`.

## Limitations and ideas

- macOS on Apple Silicon only, for now.
- You can't interrupt Claude while it's speaking yet.

Ideas: cloud voices (OpenAI, ElevenLabs), barge-in, push-to-talk on the phone page, and
Linux/Windows support. Pull requests are welcome.

## License

[MIT](LICENSE)
