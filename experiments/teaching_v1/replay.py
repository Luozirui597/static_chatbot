"""Independent fixed-candidate benchmark. Never import this in application code."""
import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from backend.teaching_actions import TeachingTurn

ROOT = Path(__file__).resolve().parents[2] / "docs/benchmarks/teaching-v1"


@dataclass(frozen=True)
class Case:
    name: str
    domain: str
    lesson: str
    question: str
    answer: str
    foil: str
    proof: str

    def candidates(self):
        if self.answer != "∅":
            yield self.answer, True
        yield self.foil, False


def cases(split):
    path = ROOT / f"{split}.md"
    if split in ("development", "validation"):
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, file = line.split()
            if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Material changed: {file}")
    else:
        path = Path(split)
    rows = [Case(*(v.strip() for v in line[1:-1].split("|")))
            for line in path.read_text().splitlines() if line.startswith("| ")][2:]
    names = {r.name for r in rows}
    if not rows or len(names) != len(rows):
        raise ValueError("Empty or duplicate material")
    for r in rows:
        if (r.name[-1] not in "ab" or any(r.name[:-1]+s not in names for s in "ab")
                or not r.proof or r.proof not in r.lesson or not r.foil or r.foil == r.answer
                or (r.answer != "∅" and r.answer not in r.proof)):
            raise ValueError(r.name)
    return rows


def proposal(row, value):
    return json.dumps(dict(action="report", value=value, sources=[row.lesson], intent=dict(
        kind="recall", request=row.question, update="none", no_ask=False,
        no_infer=False, evidence="direct")), ensure_ascii=False)


async def run(rows, arms, review=None):
    for arm in arms:
        scores = dict(positives=0, accepted=0, negatives=0, false_accepts=0, errors=0)
        pairs = {}
        for row in rows:
            pair = row.name[:-1]
            for value, good in row.candidates():
                turn = TeachingTurn(arm, "zh" if "？" in row.question else "en",
                                    row.question, (row.lesson,), require_intent=True)
                raw = proposal(row, value)
                if review:
                    result, error = await review(turn, raw)
                else:
                    result, error = turn.render(raw), False
                passed = (result == value if good else result == turn.hold) and not error
                scores["errors"] += int(error)
                scores["positives" if good else "negatives"] += 1
                scores["accepted" if good else "false_accepts"] += int(
                    not error and (passed if good else not passed))
                pairs[pair] = pairs.get(pair, True) and passed
                print(json.dumps(dict(arm=arm, case=row.name, candidate=value,
                      direct=good, rendered=result, passed=passed, error=error), ensure_ascii=False))
        print(json.dumps(dict(arm=arm, summary=scores, complete=sum(pairs.values()), pairs=len(pairs))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", help="development, validation or an independent Markdown table")
    args = cli.parse_args()
    asyncio.run(run(cases(args.split), ("a", "b", "ab")))
