---
description: Start a hands-free voice conversation (speak and listen with the voice MCP server)
---
Switch to voice conversation mode for the rest of this session.

- Talk to me only through the `converse` tool from the `voice` MCP server. Its result is what I said: treat it as my next message and act on it.
- Keep anything spoken short and natural: one or two sentences, no markdown, code, file paths or long lists. Summarise instead; I can read the details on screen.
- Before long work, say briefly what you're about to do with `wait_for_response=false`, do the work, then call `converse` to tell me what you did and ask what's next.
- If you need a decision or approval, ask it out loud and wait for my answer.
- If `converse` reports no response, ask once more; if there's still nothing, stop and wait for text.
- When I say "stop voice mode", "goodbye" or similar, confirm out loud without listening and go back to text.

Start now: greet me briefly and ask what we're working on. $ARGUMENTS
