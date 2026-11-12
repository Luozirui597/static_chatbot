# Teachable Agent

Teachable Agent uses FastAPI and SQLite in `backend/` and plain HTML, CSS, and JavaScript in `frontend/`. See [README.md](README.md) for setup and [CHANGELOG.md](CHANGELOG.md) for development history and current status.

## Git and data

- `feature/teachable-agent` is the delivery branch. Treat `feature/history-review` as a historical checkpoint and verify the intended destination before pushing.
- Keep `.env`, local conversation databases, model downloads, and original private run records outside Git. Use `.env.example` for shared configuration and review fixtures and result summaries before sharing them.

## Application contracts

- Standard, A, B, and A+B are per-session Receive teaching strategies. Preserve the contracts in `backend/teaching_strategies.py` and `backend/prompts/`. A permits one application of an explicitly taught rule. B may ask for teaching and does not infer. A+B combines bounded inference with at most one focused request for a missing teaching item and excludes direct requests for the target answer.
- Ordinary Receive teaching takes the most recent 20 stored messages before the current turn, then selects prior user messages from that window. Keep optional retrieval scoped to the same conversation and preserve source IDs. History Review is a separate user-started workflow with a frozen mode-switch boundary and privacy confirmation where required.
- Strategy and mode changes apply to future messages. Preserve saved message snapshots and validate the reply language before saving an assistant reply in the live Receive teaching path. Retain the saved user message if reply generation or validation fails.
- Use a temporary database for schema tests. Apply legacy session ID migrations through the explicit maintenance path with a consistent backup.

## Experiments and evidence

- Run the `experiments/` harnesses in isolation and keep the controlled strategy verifier outside the live chat path. Preserve frozen assets, manifests, and original results for completed batches. Use a separate version when changing experimental conditions, and report narrative and controlled pilot results separately.
- Use fake model clients and temporary SQLite databases for routine validation. Follow the experiment protocol for live runs. Distinguish simulated checks, browser observations, and real-model results. Report request success, strategy compliance, and task outcomes separately. Where a verifier and renderer are involved, evaluate the candidate and the rendered reply separately. Label AI-assisted scoring separately from independent human review.

## Checks

Run the relevant application checks from the repository root.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1 .venv/bin/python -m pytest tests -q -p no:cacheprovider
node --test tests/*.test.js
```

- Run experiments separately using their READMEs or the [experiment test commands](docs/updates/2026-11-06.md#7-本次提交前验证). Run each legacy Option A, B, and A+B suite and each corresponding web suite in a separate `unittest` process.
- For macOS launcher changes, check the affected scripts with `bash -n` and run `tests/test_demo_launcher.py` for behavior checks.
