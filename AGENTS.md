# Project rules

These instructions are the Cursor rules in `.cursor/rules`, copied here because
some agents only load `AGENTS.md` from the project root. Keep both in sync.

## test-mcp-with-tst-mcp-chat.mdc

Applies to every task in this repo.

# Test the MCP with the tst-mcp chat

After changing anything a model sees or uses through the MCP server
(`src/backlinegen/server.py`: tools, their docstrings, answers, `INSTRUCTIONS`;
the player card in `player.py` / `ui/player.html`; `skills/backlinegen/SKILL.md`),
test it the way a real MCP host uses it: with the **tst-mcp chat**, the local
test host in `~/work/tst-mcp-backline-gen` (http://localhost:3013). Unit tests
(`pytest`) check the code; the tst-mcp chat checks that a model, given only the
tool descriptions and answers, does the right thing.

The tst-mcp chat is documented in its own repo (`~/work/tst-mcp-backline-gen/README.md`).
Do not copy its docs here.

1. Start it: `cd ~/work/tst-mcp-backline-gen && npm run up` (starts it if it is down).
2. Connect to *BacklineGen MCP (stdio)*. After a server code change press
   **Restart** (or `POST /api/restart`): the server process keeps running between
   turns, so it still has the old code until restarted.
3. Run the scenario as a person would: ask in plain words (for example "make a
   backing track for ~/Music/x.mp3, it's in 3+2"), with **Skill** off to test
   the server alone and on to test server + skill. The default model is
   `meta/muse-ember-1.1`; try another from the menu when the result may depend on
   the model.
4. Drive it from a browser (local Playwright Chromium) or from the API with a
   cookie jar: `POST /api/connect {"presetId":"backlinegen"}`, then
   `POST /api/chat {"chatId", "messages", "model", "skill"}` (UI messages, as
   `useChat` sends them).
5. Review the result from its chat ID with the `review-tst-mcp-chat` skill in
   that repo (`node ~/work/tst-mcp-backline-gen/.claude/skills/review-tst-mcp-chat/scripts/show-chat.mjs <chatId>`):
   tool calls in order, inputs, full answers, the server's stderr, timings.
6. Fix model behaviour in the tool descriptions, answers, server instructions or
   the skill, not with special cases in code. Re-run the same scenario to confirm.

Report the chat ID with the result, so the user can open the chat and listen.
Delete throwaway test chats when done (hover **×**, or `DELETE /api/chats/<id>`).
