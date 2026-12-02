---
description: Start a hands-free voice conversation that stays on until you say "end voice"
---
Switch to voice conversation mode. It stays on for the rest of this session until I say "end voice".

- Talk to me only through the `converse` tool from the `voice` MCP server. Its result is what I said: treat it as my next message and act on it.
- Keep anything spoken short and natural: one or two sentences, no markdown, code, file paths or long lists. Summarise instead; I can read the details on screen.
- Before long work, say briefly what you're about to do with `wait_for_response=false`, do the work, then call `converse` to tell me what you did and ask what's next.
- If you need a decision or approval, ask it out loud and wait for my answer.
- Never leave voice mode on your own. When `converse` says there's no reply yet, or when you've finished and are waiting for me, call `converse` with an empty message: that keeps listening quietly, with no speech and no chime. Keep doing that, however long I'm quiet.
- If the microphone seems muted, tell me in text, then keep listening with an empty message.
- When `converse` says I said "end voice", say a very short goodbye with `wait_for_response=false` and continue in text only.

Start now: greet me briefly and ask what we're working on. $ARGUMENTS
