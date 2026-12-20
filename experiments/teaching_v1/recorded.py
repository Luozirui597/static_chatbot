"""Offline regression using recorded reader output on public, synthetic material."""
import argparse
import asyncio
import json
from pathlib import Path

from backend.knowledge.grounding import review
from experiments.teaching_v1.replay import cases, run


async def main(split):
    data = cases(split)
    path = Path(__file__).with_name(split + ".jsonl")
    readings = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["case"] for r in readings] != [row.name for row in data]:
        raise ValueError("Mismatched reading file")
    saved = {(row.lesson, row.question): r["review"] for row, r in zip(data, readings)}

    async def ask(messages):
        payload = json.loads(messages[1]["content"])
        lesson, = payload["lessons"]
        return saved[lesson, payload["question"]]

    async def evaluate(turn, raw):
        audit = {}
        result = await review(turn, raw, ask, audit)
        return result, audit.get("review") in {"review_error", "invalid_review", "unaligned"}

    await run(data, ("a", "b", "ab"), evaluate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["development", "validation"])
    asyncio.run(main(cli.parse_args().split))
