"""Independent contract examples. Never load gold data into the application."""
import asyncio
import json

import pytest

from backend.knowledge import grounding
from backend.teaching_actions import TeachingTurn
from experiments.teaching_v1.replay import cases


def test_frozen_public_material():
    development, validation = cases("development"), cases("validation")
    assert len(development) == 12 and len(validation) == 16
    assert not {r.lesson for r in development} & {r.lesson for r in validation}


def test_alignment_is_exact_and_unambiguous():
    quote = "Cedar holds ink"
    unit = dict(subject="Cedar", relation="holds", value="ink", qualified=False, quote=quote)
    raw = json.dumps(dict(units=[unit, unit, dict(unit, value="water")]))
    items = grounding.align("🌿 " + quote + ".", raw)
    assert len(items) == 1
    assert (items[0]["start"], items[0]["end"]) == (2, 2+len(quote))
    assert grounding.align(quote + quote, raw) == []
    for malformed in ['{"units":[],"units":[]}', "not-json", '{"units":[{}]}']:
        assert grounding.align(quote, malformed) is None


def replay(question, lesson, candidate, response, strategy="ab", citation=None):
    turn = TeachingTurn(strategy, "zh", question, (lesson,), require_intent=True)
    data = dict(action="report", value=candidate, sources=[citation or lesson],
                intent=dict(kind="recall", request=question, update="none",
                            no_ask=False, no_infer=False))

    async def blind(messages):
        assert json.loads(messages[1]["content"]) == dict(lessons=[lesson], question=question)
        return json.dumps(response, ensure_ascii=False)

    audit = {}
    reply = asyncio.run(grounding.review(turn, json.dumps(data), blind, audit))
    assert turn.reviewed_scope is None
    return reply, audit["review"]


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_scope_narrows_for_recall_but_not_wrong_attribute(arm):
    fact = "浮桥由素梨维护"
    lesson = fact + "，而只有退潮时才开放东门。"
    q = "谁维护浮桥？"
    read = dict(direct=True, quote=fact, answer="素梨", qualified=False)
    assert replay(q, lesson, "素梨", read, arm) == ("素梨", "checked")
    assert replay(q, lesson, "浮桥", read, arm)[1] == "disagreement"
    assert replay(q, lesson, "素梨", read, arm, citation="东门")[0] != "素梨"
    assert replay(q, lesson, "素梨", dict(read, quote="素梨负责浮桥"), arm)[1] == "unaligned"
    assert replay(q, lesson, "素梨", dict(read, qualified=True), arm)[1] == "unaligned"
    assert replay(q, lesson, "素梨", dict(read, direct=False), arm)[1] == "unsupported"
    assert replay(q, lesson, "素梨", {}, arm)[1] == "invalid_review"


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_no_proof_permission_is_added_by_reader(arm):
    async def forbidden(messages):
        pytest.fail("extra semantic call on a strategy action")
    turn = TeachingTurn(arm, "en", "Can U see T?", (), require_intent=True)
    data = json.dumps(dict(action="infer", intent=dict(
        kind="relation", request=turn.current, update="none", no_infer=True, no_ask=True)))
    assert asyncio.run(grounding.review(turn, data, forbidden, {})) == turn.hold


@pytest.mark.parametrize("lesson,scope", [
    ("如果新线停运，顾平会接管码头。", "顾平会接管码头"),
    ("顾平会接管码头，只有在新线停运时。", "顾平会接管码头"),
    ("假设顾平会接管码头。", "顾平会接管码头"),
])
def test_cannot_cut_off_condition_even_if_reader_agrees(lesson, scope):
    verdict = dict(direct=True, quote=scope, answer="顾平", qualified=False)
    assert replay("现在谁接管码头？", lesson, "顾平", verdict)[0] != "顾平"
