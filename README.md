# Teachable Agent

Teachable Agent is a local chat app for learning by teaching. Teach an agent
in a conversation, try different teaching strategies, or review what you
previously taught it. The app uses FastAPI, SQLite, and a plain HTML, CSS, and
JavaScript frontend.

## Quick start

Have Git and Python 3.13 available. A clean install of the manual start path
was verified on Apple Silicon with Python 3.13.3.

```bash
git clone --branch feature/teachable-agent --single-branch https://github.com/Luozirui597/static_chatbot.git
cd static_chatbot
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Start the web app from the repository root.

```bash
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the web app](http://127.0.0.1:8000), create a chat, and send a message.
The default `LLM_MODE=fake` gives a simulated reply without a model download
or API key. The app creates `data/chatbot.db` on first startup and saves
conversations across restarts. Press Ctrl+C in the terminal to stop the app.

## Using the chat

- **Model for new chats** applies to the next conversation. Use **Model for
  this chat** and **Apply** to change the model of an existing conversation.
- **Interaction mode for this chat** defaults to **Receive teaching**.
  **Corrective** changes how the agent handles future messages.
- **Teaching strategy for this chat** is available in **Receive teaching**.
  Select a strategy and click **Apply**. **Standard** uses the default
  teaching behavior. **A** can apply one taught rule, **B** can ask a
  focused teaching question without inferring, and **A+B** can do both
  within those limits. The choice is saved per conversation.
- To start **History Review**, switch from **Receive teaching** to
  **Corrective** after teaching the agent, click **Review previous teaching**
  when offered, and confirm. The review uses the teaching history captured
  at the switch. The app asks for additional confirmation when a remote
  reviewer would receive messages from a different model or profile, or
  from older turns with unknown model provenance.

Optional [teaching-history retrieval](docs/development.md#teaching-history-retrieval)
helps the agent use earlier teaching while replying in Receive teaching.

## Model setup

### Real mode

To use an OpenAI-compatible remote API, edit the `.env` you copied during
setup. Replace the placeholders with your own provider settings.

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
