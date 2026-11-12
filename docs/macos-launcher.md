# macOS demo launcher

Complete the repository and Python setup in the [Quick start](../README.md#quick-start).
The demo launcher starts or reuses Ollama, starts FastAPI, waits for both
services, and opens the chat page. For a fake-mode or remote-API run with
only FastAPI, use the manual start command in the Quick start.

## Prepare Ollama

The launcher expects Ollama at `127.0.0.1:11435`. Choose either setup below.
Install Ollama separately from the Git checkout. See the
[Ollama macOS installation guide](https://docs.ollama.com/macos).

### Reuse an existing service

If you have the Ollama CLI installed, run this in a separate terminal
and keep it open while using the demo.

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NO_CLOUD=1 ollama serve
```

The launcher reuses a healthy server on that address. Its start and stop
scripts leave the reused server running. Stop a foreground Ollama server
with Ctrl+C in the terminal where you started it.

### Let the launcher manage Ollama

Place the Ollama app bundle at `local_llm/Ollama.app` in the checkout. Its
`Contents/Resources/ollama` must be an executable regular file. Create
the runtime directories from the repository root.

```bash
mkdir -p local_llm/runtime-home local_llm/models local_llm/tmp
```

Use regular directories for these paths. The launcher uses
[`scripts/start-local-ollama.sh`](../scripts/start-local-ollama.sh) to run
the CLI on `127.0.0.1:11435` with cloud features disabled. It keeps the
runtime home, model storage and temporary files under `local_llm/`. That
directory is ignored by Git. The [original setup record](ollama-step2d-note.md)
documents the earlier runtime and model verification.

## Configure a local model

To make the local model available in the browser, edit `.env` before
starting the backend. Set the model to the exact tag you want to use.

```dotenv
LOCAL_LLM_ENABLED=true
LOCAL_LLM_PROFILE_LABEL=Qwen3.5 4B (Local)
LOCAL_LLM_API_KEY=ollama
LOCAL_LLM_API_BASE_URL=http://127.0.0.1:11435/v1
LOCAL_LLM_MODEL=qwen3.5:4b
LOCAL_LLM_REASONING_EFFORT=none
```

After Ollama is running, use a separate terminal to pull the selected tag
into that server's model store if needed. Run the command from the repository
root if using the project-local CLI.

```bash
# For an existing Ollama installation
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3.5:4b

# For the project-local Ollama installation
OLLAMA_HOST=127.0.0.1:11435 local_llm/Ollama.app/Contents/Resources/ollama pull qwen3.5:4b
```

The launcher checks server readiness. Download the model before sending the
first local message, then select the local profile under **Model for new chats**
or **Model for this chat**. See the [Ollama CLI reference](https://docs.ollama.com/cli).

## Start and stop

Double-click `Start Teachable Agent.command` in Finder, or start from
the repository root in Terminal.

```bash
bash scripts/start-demo.sh
```

The launcher stays in the foreground. Press Ctrl+C there, double-click
`Stop Teachable Agent.command`, or run the stopper from a separate terminal.

```bash
bash scripts/stop-demo.sh
```

The scripts resolve the project directory from their own location, including
paths containing spaces. A Git clone preserves the executable permissions on
the `.command` files. If Finder blocks a downloaded file, use the Terminal
commands. Closing the Terminal window is an unverified shutdown path.

## Logs and troubleshooting

| Service | Readiness check | Launcher log |
| --- | --- | --- |
| FastAPI | [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) | `local_llm/logs/backend-demo.log` |
| Ollama | [http://127.0.0.1:11435/api/version](http://127.0.0.1:11435/api/version) | `local_llm/logs/ollama-demo.log` |

The launcher resets each log immediately before starting its corresponding
process. A reused Ollama service keeps its own logs. If browser opening
fails after readiness, open [the chat page](http://127.0.0.1:8000) manually.

- If startup reports a missing Python interpreter, finish creating the
  `.venv` and installing dependencies.
- If port `8000` is occupied, startup stops. Try the stop script for a
  previous demo run. Inspect the listener if it stays occupied.
- If port `11435` is occupied by a service that fails the Ollama readiness
  check, startup stops. Inspect the listener and its logs.
- If a local model request fails after startup, check the Ollama service
  and whether `LOCAL_LLM_MODEL` matches a model in that service's store.
- If the launcher reports an unverified cleanup, inspect its diagnostics,
  log and runtime records before changing anything in `local_llm/run/`.
  The next launch uses those records to decide if it can proceed.

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
lsof -nP -iTCP:11435 -sTCP:LISTEN
```

## Process safety

- **Run ownership.** Every launch gets a unique `RUN_ID`. Records in
  `local_llm/run/*.pid` hold `PID`, `SERVICE`, `PROJECT_ROOT`, `CMD`,
  process start-time `FINGERPRINT`, and `RUN_ID`. A launcher writes new
  records without replacing existing ones and removes only its own records.
  The stopper validates that every field appears exactly once and that
  the service, project root, and command match the expected record.
- **Single-instance lock.** `mkdir demo.lock` claims the lock atomically.
  The launcher publishes the lock metadata (`PID`, `RUN_ID`, `FINGERPRINT`,
  `PROJECT_ROOT`) from a temporary file. A stale lock is reclaimed only
  after complete metadata and a trusted `gone` result for the owner.
  Incomplete metadata and unverifiable owners block the next launch.
- **Process identity and state.** The scripts verify the live command and
  start time before signalling a recorded process. They distinguish
  `alive`, `gone`, and `unknown`. Failed or unusable `ps` output is
  `unknown`, which blocks signalling and record deletion.
  The port probe requires `lsof` to return its no-listener status and
  empty output before treating a port as free. Port ownership alone
  never authorizes signalling a process.
- **Bootstrap guard.** Before forking a service, the launcher claims
  `local_llm/run/bootstrap.guard` with an atomic `mkdir`. It records the
  service, project root, command, run id, and fixed reason. It has no PID
  or fingerprint. The guard clears after a valid PID record is written,
  after confirmed bootstrap cleanup, or with a matching complete
  quarantine record whose process is verified gone.
- **Bootstrap cleanup.** Before a formal record exists, only the
  launcher's own unreaped direct child with a matching live command is
  eligible for signalling. Cleanup polls with a bounded budget and
  waits only after a fresh gone or zombie result. If the child's state
  is unknown, cleanup fails with a diagnostic and preserves evidence.
- **Quarantine.** When the bootstrap child's exit cannot be verified,
  `local_llm/run/cleanup-failed` records `PID`, `SERVICE`, `PROJECT_ROOT`,
  `CMD`, `RUN_ID`, and the fixed failure reason. A hard link publishes the
  complete record without following or replacing an existing pathname.
  If publication fails, the guard continues to block startup. A later run
  can clear a valid own-project marker after a trusted `gone` result,
  together with a matching guard if present. An alive or unknown PID,
  malformed record, mismatched reason, or standalone guard blocks startup
  pending inspection.
- **Shutdown.** Ctrl+C and SIGTERM clean up the backend first, followed by
  launcher-managed Ollama. Both scripts send SIGTERM and use a bounded
  wait. They escalate to SIGKILL only while the process still matches.
  A failed verification or failed stop exits non-zero and keeps its
  record for inspection. Repeating the stop command is safe. External
  Ollama services are left running.

## Validation

Run from the repository root.

```bash
bash -n scripts/start-demo.sh
bash -n scripts/stop-demo.sh
bash -n scripts/start-local-ollama.sh
bash -n "Start Teachable Agent.command"
bash -n "Stop Teachable Agent.command"
PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1 .venv/bin/python -m pytest tests/test_demo_launcher.py -q -p no:cacheprovider
```

The launcher tests use disposable directories and stubbed commands to
exercise readiness, port conflicts, ownership, and shutdown without running
Ollama, opening a browser, or signalling unrelated processes.
