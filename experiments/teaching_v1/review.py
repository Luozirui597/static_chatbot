"""Paid API replay. Cache one blind reading per lesson/question across fixed candidates."""
import argparse
import asyncio
import json

from backend import config
from backend.llm_client import create_llm_client
from backend.knowledge.grounding import review
from backend.review_diagnostics import LLMCallDiagnostics
from experiments.teaching_v1.replay import cases, run


async def main(split):
    if config.LLM_MODE != "real":
        raise SystemExit("Set LLM_MODE=real explicitly. This runner uses the configured API.")
    client = create_llm_client()
    cache = {}

    async def ask(messages):
        key = json.dumps(messages, ensure_ascii=False)
        if key not in cache:
            d = LLMCallDiagnostics()
            raw = await client.generate(messages, diagnostics=d)
            cache[key] = raw
            print(json.dumps(dict(call=len(cache), model=config.LLM_MODEL,
                                  ms=d.call_elapsed_ms, review=raw), ensure_ascii=False))
        return cache[key]

    async def evaluate(turn, raw):
        audit = {}
        answer = await review(turn, raw, ask, audit)
        return answer, audit.get("review") in {"review_error", "invalid_review", "unaligned"}

    await run(cases(split), ("a", "b", "ab"), evaluate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["development", "validation"])
    cli.add_argument("--paid-api", action="store_true", required=True)
    asyncio.run(main(cli.parse_args().split))
