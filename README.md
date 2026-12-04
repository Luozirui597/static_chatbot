# Teachable Agent

Teachable Agent is a local chat app for learning by teaching. Teach an agent
in a conversation using one of three teaching strategies, or review what you
previously taught it. The app uses FastAPI, SQLite, and a plain HTML, CSS, and
JavaScript frontend.

## What changed in this branch

This branch builds on the fixed A+B teaching version at commit `6363ee0`.

| Area | Fixed A+B version | Selectable teaching strategies |
| --- | --- | --- |
| Receive teaching | Every session used A+B. | Each chat can use A, B, or A+B. New chats start with A+B. Each message records the strategy in effect when it was sent. |
| Existing chats | New turns always used A+B. | Saved A, B, and A+B choices resume. Old Standard chats and chats without a saved choice use A+B for future turns. Historical message records retain their original values. |
| Chat settings | Mode, strategy badge, and model controls had separate layouts. | A shared settings panel groups mode, strategy, and model. It starts collapsed on small screens, and the active settings appear in the header. |
| English follow-ups | English replies about Chinese teaching could fail language validation. | In ordinary Receive teaching, repeated English questions can draw on recent Chinese teaching. After a language mismatch, the app can regenerate once and validates the new reply before saving it. |

## Quick start

Use Git and Python 3.13. From a terminal on macOS or Linux:

```bash
git clone --branch feature/selectable-teaching-strategies --single-branch https://github.com/Luozirui597/static_chatbot.git
cd static_chatbot
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the local chat page](http://127.0.0.1:8000) and click **+ New Chat**.
The default `LLM_MODE=fake` provides simulated replies for checking the UI
and persistence. To try the teaching strategies with a real model, follow
**Real mode** below and restart the server. Conversations are stored in
`data/chatbot.db` by default. Press Ctrl+C to stop the server.
For a study, record the commit reported by `git rev-parse HEAD` and the model
used so the same setup can be reproduced.

## Using the chat

1. Set **Model for new chats** before creating a conversation, or use
   **Chat settings → Model → Apply** for the current conversation.
2. In **Chat settings**, select **Receive teaching** as the interaction mode.
   Choose a **Teaching strategy** and click its **Apply** button. The header
   shows the active choice. On a phone, tap **Chat settings** to expand it.
3. Teach a rule and ask the agent to use it. **A** may apply one explicitly
   taught rule and stops if a premise is missing. **B** can request more
   teaching and reports conclusions directly taught by the user. **A+B**
   may make one permitted inference or ask a focused question about a
   missing premise. These are the intended behaviors to check with a real model.
4. To try a language switch, teach the agent a simple relation in Chinese,
   ask for a conclusion, then send `why?` followed by `why` in the same chat.
   The explanation should be in English and may quote Chinese source terms.
5. To start **History Review**, switch from **Receive teaching** to
   **Corrective**, click **Review previous teaching** when offered, and
   confirm. The review uses the teaching history captured at the switch.

Optional [teaching-history retrieval](docs/development.md#teaching-history-retrieval)
helps the agent use earlier teaching while replying in Receive teaching.

## Model setup

### Real mode

To use an OpenAI-compatible remote API, edit the `.env` you copied during
setup. For a class trial, use the provider base URL and exact model name
used for the study.

```dotenv
LLM_MODE=real
LLM_API_KEY=<your-api-key>
LLM_API_BASE_URL=<provider-base-url>
LLM_MODEL=<provider-model-name>
```

Restart with the same Uvicorn command. With the optional local model profile
disabled, this path needs only the configured remote API. If an old chat is
read-only after the configuration changes, rebind it with **Model for this
chat** or start a new one. Keep `.env` private.

### One-command start and stop on macOS

The demo launcher runs the app and starts or reuses Ollama on port `11435`.
Complete the Quick start setup, then follow the
[macOS launcher guide](docs/macos-launcher.md) to prepare Ollama and configure
a local model. Use the matching Start and Stop `.command` files in Finder
or run these commands from the repository root.

```bash
bash scripts/start-demo.sh
```

```bash
bash scripts/stop-demo.sh
```

## Documentation

| Guide | Contents |
| --- | --- |
| [Development](docs/development.md) | Code layout, chat and review behavior, API, configuration, database maintenance, and tests |
| [macOS launcher](docs/macos-launcher.md) | Ollama setup, demo startup and shutdown, logs, and troubleshooting |
| [Changelog](CHANGELOG.md) | Changes by component |
| [Development update](docs/updates/2026-11-06.md) | Experiment results, validation, and known follow-ups for the 2026-11-06 update |

When the app is running, [Swagger UI](http://127.0.0.1:8000/docs) lists the API
endpoints and request schemas.

## Current limitations

The app is designed for a single user on `127.0.0.1`. It has no login,
streaming replies, or individual message editing. Keep it on the loopback
address. For remote API compatibility, consult your provider's supported
chat completions parameters.
