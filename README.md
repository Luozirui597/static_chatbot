# Teachable Agent

Teachable Agent is a local chat app for learning by teaching. Teach an agent
in a conversation using one of three teaching strategies, or review what you
previously taught it. The app uses FastAPI, SQLite, and a plain HTML, CSS, and
JavaScript frontend.

[通用教学理解基准 v1 · 材料、来源与评分](docs/benchmarks/teaching-v1/README.md)

[正式网页测试操作单](docs/benchmarks/WEB.md) · [V7 实现和限制](docs/updates/2026-12-21.md) · [首轮网页观察](docs/benchmarks/web-v7-01.md)

## What changed in this branch

`feature/general-knowledge-v7` adds optional exact source spans, conservative
partial edits for agent memory and a separate model reading for single-answer
recall. Set `TEACHING_ENGINE=v7` before startup in a separate database.
This uses additional API calls. V6 remains the default for existing studies.

`feature/agent-memory` extends V6 (`bb7ebe3`). Choose **Memory for new chats**
before clicking **+ New Chat**. The current chat retains its original assignment.

| Memory scope | Earlier turns | Other chats |
| --- | --- | --- |
| `agent` (real API default) | Yes | Active teaching for the same learner |
| `session` (legacy chats and local or fake default) | Yes | None |
| `disabled` | None | None |

Use **+ New Agent** for an empty learner. **View memory** shows sources,
lets you forget or reset knowledge, and supports reviewed legacy imports.
Deleting a chat preserves its agent knowledge. Forget and reset stop recall
and clear recent teaching context across this learner's chats. They retain
the stored data. All three scopes save transcripts.

Set `MEMORY_MODE=agent`, `session` or `disabled` on the server to lock the
scope. Management defaults off when locked. Use a separate database per
participant and independent condition. This app has no user authentication.
See the [experiment guide in Chinese](docs/updates/2026-12-20.md).

In ordinary **Receive teaching** with an API model, the model
proposes an action and cites what the teacher said. The backend checks the
action against the selected strategy, the available sources and the rules
below before saving the reply.

| Strategy | When a rule applies | When one premise is missing |
| --- | --- | --- |
| A | Apply one taught rule and label the result `[inferred]`. | State the gap and stop. |
| B | Report only what the teacher directly stated. | May ask for one teaching item, including the target itself. |
| A+B (default) | Apply one taught rule and label the result `[inferred]`. | May ask for one missing premise without asking for the target answer. |

A direct answer takes priority in all three strategies. V6 supports one
application of a taught relation, condition, category property, combination
of relations or deterministic operation. The local model keeps its earlier
prompt behavior. History Review and frozen experiments run separately.

**Before using an API model**, allow for a larger context. The backend
can select teacher messages from the last 200 stored messages in the chat
and may send up to six earlier teaching excerpts (4,000 characters total)
to the provider, including other chats belonging to the same learner in
Agent mode. Use a separate database when comparing versions. Earlier
branches may reject the new tables at startup.

See the [V6 update in Chinese](docs/updates/2026-12-19.md) for a worked
example, supported rules, limitations and offline test results.

## Quick start

Use Python 3.13. From the root of this checkout on macOS or Linux:

```bash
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

See [teaching-history retrieval](docs/development.md#teaching-history-retrieval)
for the V6 source selection rules and the older optional paths.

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
| [V6 update](docs/updates/2026-12-19.md) | Verified teaching actions, memory and offline validation |
| [Development update](docs/updates/2026-11-06.md) | Experiment results, validation, and known follow-ups for the 2026-11-06 update |

When the app is running, [Swagger UI](http://127.0.0.1:8000/docs) lists the API
endpoints and request schemas.

## Current limitations

The app is designed for a single user on `127.0.0.1`. It has no login,
streaming replies, or individual message editing. Keep it on the loopback
address. For remote API compatibility, consult your provider's supported
chat completions parameters.
