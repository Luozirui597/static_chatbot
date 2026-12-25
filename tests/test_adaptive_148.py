"""V14.8A contracts. Synthetic fixtures only, no user messages or persistent sessions."""
import asyncio
import json

import pytest

from backend.exceptions import LLMError
from backend.knowledge import budget, languages, presentation, recall, scoped
from backend.teaching_followups import Dialogue
from backend.teaching_intent import Intent
from tests.test_adaptive_145 import fixture, action
from tests.test_adaptive_145b import Checks, audit


def log(shape="multiple"):
    a = audit()
    a.update(recall_revision=3, evidence_revision=1, proof_revision=1)
    a["language"]["shape"] = shape
    return a


def run(turn, raw, a, *items, route=presentation.review):
    ask = Checks(*items)
    reply = asyncio.run(route(turn, raw, ask, a, {}))
    assert not ask.items
    return reply, ask.calls


def verdict(issue="ok", **changes):
    fields = dict(direct=True, bound=True, complete=True, faithful=True,
                  unambiguous=True, declarative=True, ready=True,
                  items=[dict(part=1, issue=issue), dict(part=2, issue="ok")])
    return dict(fields, **changes)


ONE = "Copper marks the entry, not the exit."
TWO = "Silver marks the desk."
Q = "What do Copper and Silver mark?"


def setup(policy="b"):
    turn = fixture(Q, ONE, TWO, strategy=policy)
    raw = action(turn, text="not evidence", sources=[ONE, TWO])
    plan = dict(focus="fact", parts=[dict(request="Copper", support=ONE, answer="entry"),
                                     dict(request="Silver", support=TWO, answer=TWO)])
    return turn, raw, plan, log()


@pytest.mark.parametrize("policy", ["a", "b", "ab"])
@pytest.mark.parametrize("gap", ["missing_owner", "missing_context", "missing_condition",
                                  "missing_contrast"])
def test_restore_only_omitted_literal_context(policy, gap):
    t, raw, plan, a = setup(policy)
    result, calls = run(t, raw, a, plan, verdict(gap, complete=False), verdict())
    assert result == ONE + " · " + TWO
    assert calls[1][1]["displayed"] == "entry · " + TWO
    assert calls[2][1]["displayed"] == result
    assert all("not evidence" not in json.dumps(x) for x in calls)
    assert a["relocation"]["reviews"][0]["issues"] == [dict(part=1, issue=gap)]
    assert len(a["relocation"]["reviews"]) == 2 and a["repair_stage"] == "restore_context"
    assert not t.reviewed_parts and not t.verified_declaration
    assert budget.reusable(a, result, "en") and not budget.reusable(a, ONE, "en")
    a["projected_ids"] = [11]
    assert not budget.reusable(a, result, "en")


@pytest.mark.parametrize("bad", [
    verdict("wrong_subject", bound=False), verdict("unsafe", declarative=False),
    verdict("missing_item", complete=False), verdict("missing_context", faithful=False),
    verdict("missing_context", unambiguous=False), verdict("missing_context", direct=False),
    verdict("ambiguous"), verdict(complete=False), verdict(items=[]), {},
    verdict(items=[dict(part=1, issue="ok")]*2),
    verdict(items=[dict(part=2, issue="ok"),dict(part=1, issue="ok")]),
    verdict(items=[dict(part=1, issue="not_a_code"),dict(part=2, issue="ok")]),
])
def test_uncertainty_and_veto_are_terminal(bad):
    t, raw, plan, a = setup()
    answer, _ = run(t, raw, a, plan, bad)
    assert answer == t.hold and "validated_output" not in a and "repair_stage" not in a


@pytest.mark.parametrize("prior", [True, False])
def test_shared_budget(prior):
    t, raw, plan, a = setup()
    bad = verdict("missing_owner", bound=False)
    if prior:
        assert budget.repair_once(a, "connection")
    answer, _ = run(t, raw, a, plan, bad, *([] if prior else [bad]))
    assert answer == t.hold and not t.reviewed_parts
    assert a["repair_stage"] == ("connection" if prior else "restore_context")


@pytest.mark.parametrize("bad,reason", [
    (dict(request="missing"), "invalid_request_span"),
    (dict(answer="other"), "nonunique_or_partial"),
    (dict(support="Never mentioned."), "nonunique_or_partial")])
def test_locator_is_not_authority(bad, reason):
    t, raw, plan, a = setup()
    plan["parts"][0].update(bad)
    answer, _ = run(t, raw, a, plan)
    assert answer == t.hold and a["relocation"]["status"] == reason


def test_no_widening_into_edit():
    text = "Replace zinc with copper."
    t = fixture("Name the metals.", text)
    t.dialogue = Dialogue(intents=((1, Intent("none", "", "correct", text, True, True,
                                                 retired="zinc", replacement="copper")),))
    plan = dict(focus="fact", parts=[dict(request="metals", support=text, answer="zinc")])
    a = log()
    answer, _ = run(t, action(t, text="zinc", sources=[text]), a, plan)
    assert answer == t.hold and a["relocation"]["status"] == "replacement_guard"


@pytest.mark.parametrize("issue", ["ok", "missing_contrast", "unsupported"])
def test_scope_comparison_does_not_silently_delete_negative(issue):
    text = "The mark indicates storage, not disposal."
    t = fixture("What does the mark indicate?", text)
    value = "storage, not disposal"
    a = log("single")
    reply, calls = run(t, action(t, value=value, sources=[text]), a,
                       dict(direct=True, quote=text, answer="storage", qualified=False, ready=True),
                       dict(same_subject=True, same_relation=True, same_value=True,
                            scope_complete=issue=="ok", issue=issue), route=scoped.review)
    assert calls[1][1]["final_answer"] == value
    assert reply == (value if issue=="ok" else t.hold)
    assert a["decisions"][-1]["issue"] == issue
    assert not budget.reusable(a, reply, "en")


def pick_turn():
    text = "Change brass to stone."
    t = fixture("Give only the letter. A brass / B stone", text)
    t.dialogue = Dialogue(intents=((1, Intent("none", "", "correct", text, True, True,
                                              retired="brass", replacement="stone")),))
    return t, action(t, text="B", sources=[text]), log("single")


@pytest.mark.parametrize("label,rows,only,valid", [
    ("B",[1],True,True), ("A",[1],True,False), ("B",[2],True,False),
    ("B",[1,1],True,False), ("B",[1],False,False)])
def test_option_is_not_evidence(label, rows, only, valid):
    t, raw, a = pick_turn()
    check = dict(direct=True, safe=True, unique=True, complete=True)
    answer, calls = run(t, raw, a, dict(label=label, rows=rows, label_only=only),
                        *([check] if valid else []))
    assert answer == ("B" if valid else t.hold)
    assert a["validation"]["route"] == "selection"
    assert calls[0][1]["replacements"] == {"1":"stone"}


@pytest.mark.parametrize("veto", ["direct","safe","complete","unique"])
def test_label_requires_full_independent_agreement(veto):
    t, raw, a = pick_turn()
    check = dict(direct=True, safe=True, unique=True, complete=True)
    check[veto] = False
    assert run(t, raw, a, dict(label="B",rows=[1],label_only=True), check)[0] == t.hold


def test_translation_has_one_shared_repair():
    a = log()
    checks = dict(language=True, faithful=True, same_act=True)
    ask = Checks(dict(text="船"), dict(checks,issue="wrong_unit"),dict(text="船队"),dict(checks,issue="ok"))
    result = asyncio.run(languages.translate(ask, "fleet", "zh", a, question="单位？"))
    assert result == "船队" and ask.calls[2][1]["repair"]["issue"] == "wrong_unit"
    assert a["repair_stage"] == "language"


def test_translation_cannot_reset_prior_budget():
    a = log()
    budget.repair_once(a, "restore_context")
    ask = Checks(dict(text="船"),dict(language=True, faithful=False,same_act=True,issue="wrong_unit"))
    with pytest.raises(LLMError):
        asyncio.run(languages.translate(ask, "fleet", "zh", a, question="单位？"))
    assert len(ask.calls) == 2


@pytest.mark.parametrize("prefix,suffix", [
    ("The location changes. ", ""), ("", " Capacity stays the same."),
    ("Notice. ", " Keep the shift.")])
def test_correction_checks_use_visible_individual_sentences(prefix, suffix):
    t, raw, a = pick_turn()
    text = prefix + "Replace brass with stone." + suffix
    t.history = (text,)
    t.dialogue = Dialogue(intents=((1, Intent("none", "", "correct", text, True, True,
                                                 retired="brass", replacement="stone")),))
    answer, _ = run(t, raw, a, dict(label="B",rows=[1],label_only=True),
                    dict(direct=True, safe=True, unique=True, complete=True))
    assert answer == "B"


def test_multi_sentence_replacement_never_reconstitutes_a_claim():
    t, raw, a = pick_turn()
    text = "Use stone. Never paint it."
    t.history = (text,)
    t.dialogue = Dialogue(intents=((1, Intent("none", "", "correct", text, True, True,
                                                 retired="brass", replacement="stone. Never")),))
    answer, _ = run(t, raw, a)
    assert answer == t.hold and a["selection"]["status"] == "inactive_replacement"


def test_target_language_is_checked_after_literal_content():
    t, raw, plan, a = setup()
    t.language = "es"
    a["language"].update(target="es",requested="es")
    reply, calls = run(t, raw, a, plan, verdict(ready=False))
    assert "BEFORE translation" in calls[1][0]
    assert reply != t.hold and not budget.reusable(a, reply, "es")
    out = "entrada · Plata marca el escritorio."
    ask = Checks(dict(text=out), dict(language=True,faithful=True,same_act=True,issue="ok"))
    assert asyncio.run(languages.display(t, reply, "es", ask, a)) == out
    assert len(ask.calls)==2 and "wrong_language" in ask.calls[-1][0]


def test_actual_source_layout_veto_is_not_language_switch():
    t, raw, plan, a = setup()
    answer, calls = run(t, raw, a, plan, verdict("layout_violation", complete=False, ready=False))
    assert answer == t.hold and len(calls)==2
    assert a["relocation"]["reviews"][0]["issues"] == [dict(part=1,issue="layout_violation")]


def test_conflicting_content_verdict_still_fails_closed():
    t, raw, plan, a = setup()
    answer, _ = run(t, raw, a, plan, verdict("layout_violation", ready=False))
    assert answer == t.hold and a["relocation"]["status"]=="inconsistent_review"


def test_value_veto_does_not_expose_answer_or_option():
    t, _, _, a = setup()
    a["selection"] = dict(status="accepted", label_only=False, label="C")
    t.verified_format = "value"
    check = dict(language=True, faithful=False, same_act=True, issue="wrong_subject")
    ask = Checks(dict(text="入口"), check, dict(text="入口"), check)
    assert asyncio.run(presentation.display(t, ONE, "zh", ask, a)) == languages.TEMPLATES["zh"][1]
    assert a["validation"]["hold_reason"] == "translation_guard"
    assert a["validation"]["outcome"] == a["display"] == "hold"
    assert len(ask.calls) == 4 and a["repair_stage"] == "language"


def test_malformed_value_review_is_still_protocol_error():
    t, _, _, a = setup()
    t.verified_format = "value"
    ask = Checks(dict(text="入口"), {}, dict(text="入口"), {})
    with pytest.raises(LLMError) as error:
        asyncio.run(languages.display(t, ONE, "zh", ask, a))
    assert not isinstance(error.value, languages.RecallVeto)


def test_translation_provider_error_is_not_a_veto():
    t, _, _, a = setup()
    t.verified_format = "value"

    async def broken(messages):
        raise LLMError("service unavailable", 503)

    with pytest.raises(LLMError, match="service unavailable"):
        asyncio.run(languages.display(t, ONE, "zh", broken, a))


def test_detailed_prompts_have_one_schema_each():
    t, raw, plan, a = setup()
    _, calls = run(t, raw, a, plan, verdict())
    assert calls[0][0].count('"focus"') == 1 and '"request"' in calls[0][0]
    assert calls[1][0].count('"direct"') == 1 and '"items"' in calls[1][0]
    assert "booleans only" not in calls[1][0]
    ask = Checks(dict(text="入口"), dict(language=True, faithful=True, same_act=True, issue="ok"))
    asyncio.run(languages.translate(ask, "entry", "zh", a, question=Q))
    assert ask.calls[-1][0].count('"same_act"') == 1
    assert languages.RECALL_CHECK_SCHEMA in ask.calls[-1][0]


def test_legacy_review_cannot_authorize_a_translation():
    ask = Checks(dict(text="入口"), dict(language=True, faithful=True, same_act=True),
                 dict(text="入口"), dict(language=True, faithful=True, same_act=True))
    a = log()
    with pytest.raises(LLMError):
        asyncio.run(languages.translate(ask, "entry", "zh", a, question=Q))
    assert a["language_checks"] == ["invalid_check", "invalid_check"]
