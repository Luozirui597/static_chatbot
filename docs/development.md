# Development guide

Start with the [Quick start](../README.md#quick-start) to set up a checkout.
`feature/teachable-agent` is the development and sharing branch and includes
History Review. `static-baseline-v1` preserves the original Static Chatbot.

## Code layout

| Path | Responsibility |
| --- | --- |
| [`backend/main.py`](../backend/main.py), [`backend/schemas.py`](../backend/schemas.py) | FastAPI routes, startup, and request/response models |
| [`backend/chat_service.py`](../backend/chat_service.py), [`backend/llm_client.py`](../backend/llm_client.py) | Session operations, message persistence, and model calls |
| [`backend/config.py`](../backend/config.py), [`backend/llm_profiles.py`](../backend/llm_profiles.py) | Environment settings and available model profiles |
| [`backend/teaching_strategies.py`](../backend/teaching_strategies.py), [`backend/prompts/`](../backend/prompts/), [`backend/reply_language.py`](../backend/reply_language.py) | Teaching strategy contracts and reply-language handling |
| [`backend/history_boundary.py`](../backend/history_boundary.py), [`backend/history_review_service.py`](../backend/history_review_service.py) | Mode-switch boundaries, review selection and execution |
| [`backend/programmatic_history/`](../backend/programmatic_history/), [`backend/general_history/`](../backend/general_history/) | Optional retrieval of earlier teaching for chat replies |
| [`backend/models.py`](../backend/models.py), [`backend/database.py`](../backend/database.py) | SQLite models and startup schema handling |
| [`frontend/`](../frontend/) | Browser UI and static assets, served directly by FastAPI |
| [`scripts/`](../scripts/), [`tests/`](../tests/), [`experiments/`](../experiments/) | Launch scripts, application tests, and isolated experiment runners |

## Session messages

1. The UI submits a message to the session API. The backend resolves the
   model profile, interaction mode, teaching strategy, and prompt version.
   New sessions default to Receive teaching. A mode change applies to
   future turns and leaves the model binding intact.
2. Ordinary Receive teaching reads the most recent 20 stored message rows
   in the session before filtering for user messages. The user messages
   inform the context and the reply-language decision. Optional retrieval
   can bring in earlier teaching from the same session.
3. The user message is committed before the model call. It records the
   model profile, kind and model, interaction mode, teaching strategy,
   and prompt version used for the turn. The strategy and language
   instructions carry through retrieval and clarification replies.
4. The backend checks the production Receive teaching reply against the
   resolved language before saving it. If the call or validation fails, the
   committed user message remains. The frontend reloads session messages
   after a send error to reconcile what was saved. Message display uses
   sanitized Markdown and MathML with a plain-text fallback.

The session model is resolved from its saved binding. If the profile is
unavailable, its model has changed, or the binding predates model tracking,
the user can read the history and rebind the session. Changing a binding
preserves previous message snapshots. Older messages keep unknown snapshot
fields. Switching a chat with history to a remote API model can require
confirmation because later requests may send prior messages to that model.

Standard, A, B, and A+B map to `baseline`, `a`, `b`, and `ab`. Strategy A
allows one application of an explicitly taught rule. B may ask one focused
question about missing teaching and leaves inference out. A+B permits one
taught-rule application and at most one focused teaching request. Questions
ask for missing teaching and avoid asking the teacher to supply the target
answer. These behaviors are prompt contracts, and compliance is evaluated
on model outputs.

The production `backend.main` service fixes Receive teaching to `ab`. New
sessions store `ab`; later Receive turns in older sessions also use `ab`
without rewriting their saved session setting. Session responses expose the
effective `ab` strategy with `teaching_strategy_switchable=false`, and the
production strategy-switch endpoint rejects every valid strategy value.
New Receive messages record the actual `ab` snapshot. Existing message
snapshots remain unchanged. Standard, A, and independent B remain available
only to separately constructed experiment services; there is no production
environment setting that restores strategy selection.

## History Review

- Each actual interaction-mode change writes a `mode_switch_events` row
  with an immutable upper message boundary and a reviewable user-message
  count where applicable. An eligible Receive teaching → Corrective
  switch offers a review. Starting the review is a separate user action.
- The review service derives the lower bound from the preceding Corrective
  → Receive teaching switch or the session start. It freezes that lower
  bound, the reviewer profile/model, prompt version, source selection
  policy, and the selected source ids and text. It selects eligible user
  messages newest-first within a versioned budget.
- An API reviewer needs additional acknowledgement if a selected message's
  profile id, profile kind, or model snapshot differs from the reviewer's.
  The UI shows the source count, reviewer, and whether sources were
  truncated. Local and fake reviewers only use the ordinary start dialog.
- The database allows one review per session and mode-switch event. An
  atomic update claims a `pending` review for execution. It moves to
  `running` and then `completed` or `failed`. The bounded two-stage
  pipeline makes at most four calls per attempt. Strict parsing validates
  the output before storing a summary and findings.
- While a review runs, its session stays busy. The panel can reload
  detail, recheck status, or continue a pending review. Other sessions
  remain usable.

## API

Run the app and open [Swagger UI](http://127.0.0.1:8000/docs) for routes and
schemas. The chat page uses `/api/sessions` and its child routes. The legacy
`POST /api/chat` route provides stateless chat for existing clients.

- The production `PATCH /api/sessions/{session_id}/teaching-strategy` route
  returns `409` for every valid strategy value, including `ab`. Session
  responses expose effective `ab` and `teaching_strategy_switchable=false`.
  Messages expose a nullable `teaching_strategy_snapshot`; old values remain
  readable and new Receive turns store `ab`.
- `GET /api/sessions/{session_id}/mode-switch-events` lists switches in both
  directions. Events with a `null` reviewable count are ineligible.
- `POST /api/sessions/{session_id}/history-reviews` returns `201` for a new
  review and `200` for reuse of an existing review of the same event. An
  ineligible event returns `422`. A request requiring remote acknowledgement
  returns `409` with `history_review_remote_ack_required` and confirmation
  metadata. An execution conflict returns `409` with
  `history_review_execution_conflict`.

## Configuration

[`.env.example`](../.env.example) lists the supported settings. Environment
variables set before startup take precedence over `.env`. Restart the
backend after changing configuration.

- `LLM_MODE=fake` is the default. It validates installation, startup, message
  persistence, and history reload only; it cannot validate real-model A+B
  compliance, focused questions, `[inferred]`, or relation inference. For
  `real`, configure `LLM_API_KEY`, `LLM_API_BASE_URL`, and `LLM_MODEL`.
  Optional reasoning effort is `none`, `low`, `medium`, or `high`, depending
  on provider support. A real-model trial must record and use the specified
  full release commit and model name.
- The default profile id is `default`. Setting `LOCAL_LLM_ENABLED=true`
  adds the separate `local` profile using `LOCAL_LLM_*` settings. The
  backend uses the session's selected profile without automatic fallback.
  See [local model setup](macos-launcher.md#configure-a-local-model).
- `DATABASE_URL` defaults to `sqlite:///data/chatbot.db`. Use a separate
  SQLite file for disposable development checks.

### Teaching-history retrieval

Both optional paths are off by default. In Receive teaching, fixed relation
questions can use the reviewed `PROGRAMMATIC_HISTORY_*` path before the
`GENERAL_HISTORY_*` path handles eligible general questions. Both retrieve
from the current session and keep source message ids. This runs during a
chat reply and has no mode-switch or review lifecycle.

| Path | Enable | Required matching settings |
| --- | --- | --- |
| Fixed relation history | `PROGRAMMATIC_HISTORY_ENABLED=true` | `PROGRAMMATIC_HISTORY_PROFILE_ID`, `PROGRAMMATIC_HISTORY_MODEL` |
| General teaching history | `GENERAL_HISTORY_ENABLED=true` | `GENERAL_HISTORY_PROFILE_ID`, `GENERAL_HISTORY_MODEL` |

Use the resolved API profile id and exact model name with a local SQLite
database. Missing or mismatched settings leave the ordinary chat path
available. The general path defaults to a 3-second decision timeout and a
12-second overall retrieval budget. See the [environment example](../.env.example)
and the [retrieval update](updates/2026-11-06.md#2-按需教学历史检索) for
settings and evaluation results.

## Storage and maintenance

The default SQLite database stores sessions, messages, setting and snapshot
records, mode-switch events, and review details. Deleting a session cascades
to its messages and related review data. Startup tracks supported schema
upgrades in `schema_migrations`. Session IDs in the current schema use
SQLite `AUTOINCREMENT` so an old URL cannot be reused for a new session.

If startup reports a known legacy session ID schema that requires maintenance,
stop the backend before running the maintenance command. Substitute the
absolute path to that SQLite database and a new backup file outside the
repository. The tool creates a consistent SQLite backup before migrating.
Check its result before restarting. Startup rejects unknown schemas, which
need inspection before maintenance.

```bash
.venv/bin/python -m backend.session_id_migration \
  --database-url sqlite:////absolute/path/to/chatbot.db \
  --backup-path /absolute/path/to/backups/chatbot-before-session-id-migration.db
```

Keep `.env`, SQLite files and backups, model downloads, and private run
outputs outside Git. API credentials stay in the backend. A session's
`asyncio.Lock` serializes work within one backend process. Multiple workers
or app instances would need shared coordination. The app has no
authentication and is intended for local single-user use.

## Validation and experiments

Run the application suites from the repository root. Pytest configures fake
mode and uses in-memory or temporary SQLite databases. The Node suite uses
the built-in test runner and needs no frontend build.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1 .venv/bin/python -m pytest tests -q -p no:cacheprovider
node --test tests/*.test.js
```

For launcher changes, use the [launcher checks](macos-launcher.md#validation).
Run each frozen legacy strategy suite in its own process using the
[recorded validation commands](updates/2026-11-06.md#7-本次提交前验证).
Whole-repository pytest collection mixes incompatible experiment imports.

Production prompts are versioned in `backend/prompts/`. The frozen
strategy assets and runners in `experiments/` have their own contracts and
results. Keep controlled follow-ups in their versioned experiment directory
and distinguish mocked application checks from real model evidence. See
the [experiment update](updates/2026-11-06.md#6-独立实验冻结资产与评分) for
the evidence and remaining evaluation work.
