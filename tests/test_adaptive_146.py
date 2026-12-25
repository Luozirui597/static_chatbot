"""V14.6 local contracts. No live clients, production databases or replay."""
import asyncio
import json

import pytest

from backend import config, validation_trace as trace
from backend.knowledge import current, languages, presentation, proof
from backend.teaching_intent import Intent
from backend.teaching_memory import MemoryTrace
from tests.test_adaptive_145 import fixture
from tests.test_adaptive_145b import Checks
from tests.test_validation_trace import db_env, run_case, LANG, events

FACT = "The cabinet is lilac."
Q = "What colour is the cabinet?"
OPT = "A grey / B lilac"
FORMAT = "Return the letter."
YES = dict(asserted=True, complete=True, separate=True, stable=True, clear=True)
PICK = dict(label="B", row=1, quote=FACT, label_only=True)
GOOD = dict(unique=True, direct=True, complete=True, safe=True, ready=True)
FIELDS = dict(direct=True, bound=True, complete=True, faithful=True,
              unambiguous=True, declarative=True, ready=True)


def audit():
    return dict(engine="v14-adaptive", adaptive_revision=5, adaptive_patch="B",
                evidence_revision=1, language=dict(target="en", shape="single"))


def split(*pairs):
    return dict(parts=[dict(role=k, text=t) for k, t in pairs])


def choice():
    return split(("lesson", FACT), ("request", Q), ("format", FORMAT), ("options", OPT))


def response(update="teach", **kwargs):
    return dict(action="report", text="B", sources=[FACT], intent=dict(
        kind="recall", update=update, request=Q, qualifier=FORMAT, purpose="presentation",
        no_ask=False, no_infer=False, **kwargs))


def text(parts):
    return " ".join(x["text"] for x in parts["parts"])


def ask_case(turn, data, *items, log=None):
    ask = Checks(*items)
    log = audit() if log is None else log
    reply = asyncio.run(presentation.review(turn, json.dumps(data), ask, log, {}))
    assert not ask.items
    return reply, log, ask.calls


@pytest.mark.parametrize("mode", ["agent", "session", "disabled"])
@pytest.mark.parametrize("policy", ["a", "b", "ab"])
def test_real_pipeline_with_fixed_client(db_env, monkeypatch, mode, policy):
    from backend import teaching_audit
    monkeypatch.setattr(teaching_audit, "_DETAILS", True)
    outputs = [dict(LANG, mixed=True), response(), choice(), YES, PICK, GOOD]
    if mode != "disabled":
        outputs.insert(4, dict(observation=True, units=[]))
    calls, messages, records, facts = run_case(outputs, mode, policy, [text(choice())])
    version = {"off": "v14.8A", "trace": "v14.8B0", "write": "v14.8B1",
               "fields": "v14.8B"}[config.TEACHING_EDIT_STAGE]
    if config.TEACHING_EDIT_STAGE == "fields" and config.TEACHING_DRAFT_STAGE != "off":
        version = {"fields": "v14.8C1-r2", "full": "v14.8C-r2",
                        "guarded": "v14.8D-r2", "applied": "v14.8E-r2",
                        "current": "v14.8F", "routed": "v14.8G",
                        "local": "v14.8H", "aligned": "v14.8I",
                        "integrated": "v14.8J"}[config.TEACHING_DRAFT_STAGE]
    assert messages[-1][1] == "B" and version in messages[-1][2]
    annotation, lookup, _ = records[0]
    assert lookup.get("edit_stage", "off") == config.TEACHING_EDIT_STAGE
    assert not lookup.get("projected_ids")
    assert lookup["current_evidence"]["status"] == "verified"
    assert len(facts) == int(mode == "agent")
    if mode == "agent":
        assert facts[0][0] == FACT
    if mode == "disabled":
        assert annotation is None and "revision" not in lookup
    else:
        assert json.loads(annotation)["length"] == len(FACT)
    diag = events(db_env)[0]["synthetic"]["validation"]
    assert diag["version"] == 3 and lookup["recall_revision"] == 3 and diag["current"]["count"] == 1
    assert diag["projection"] == []
    assert json.loads(json.loads(calls[-2])[1]["content"])["lessons"] == {"1": FACT}


@pytest.mark.parametrize("key", list(YES))
def test_no_bypass_after_partition_veto(key):
    turn = fixture(text(choice()))
    answer, log, _ = ask_case(turn, response(), choice(), dict(YES, **{key:False}))
    assert answer == turn.hold and turn.intent is None
    assert log["validation"]["hold_reason"] == "partition_rejected"


@pytest.mark.parametrize("parts,reason", [
    (split(("request", Q), ("options", OPT)), "partition_coverage"),
    (split(("lesson", FACT), ("request", Q), ("lesson", FORMAT+" "+OPT)), "options_mismatch"),
    (split(("edit", FACT), ("request", Q), ("format", FORMAT), ("options", OPT)), "edit"),
    (split(("lesson", FACT+" "+Q), ("request", FORMAT), ("options", OPT)), "request_mismatch"),
    (dict(parts=[]), "partition_coverage"),
    ({"unknown":True}, "partition_schema")])
def test_partition_requires_complete_original(parts, reason):
    turn = fixture(text(choice()))
    result, log, _ = ask_case(turn, response(), parts)
    assert result == turn.hold and log["current_evidence"]["status"] == reason


def test_option_only_not_evidence():
    parts = split(("request", Q), ("format", FORMAT), ("options", OPT))
    turn = fixture(text(parts))
    result, log, _ = ask_case(turn, response(), parts)
    assert result == turn.hold and log["current_evidence"]["status"] == "no_teaching"


def test_mixed_ignores_stale_unauthorized_history():
    t = fixture(text(choice()))
    t.history = ("The cabinet is grey.",)
    answer, log, calls = ask_case(t, response("none"), choice(), YES,
                                  dict(PICK, row=2), GOOD)
    assert answer == "B" and t.intent.update == "none"
    assert all("cabinet is grey" not in json.dumps(row) for _, row in calls)
    assert t.history == ("The cabinet is grey.",) and not t.dialogue.intents


@pytest.mark.parametrize("veto", list(GOOD)[:-1])
def test_selection_needs_independent_checks(veto):
    t = fixture(text(choice()))
    result, log, _ = ask_case(t, response(), choice(), YES, PICK, dict(GOOD, **{veto:False}))
    assert result == t.hold and log["selection"]["status"] == "choice_guard"


@pytest.mark.parametrize("order", ["before","after","around"])
def test_multifield_read_only(order):
    a, b, q = "Le cercle porte MX-12.", "Le carré porte HT-83.", "Give both codes in order."
    parts = [("lesson", a), ("lesson", b)]
    parts.insert({"before":0,"after":2,"around":1}[order], ("request", q))
    segments = split(*parts)
    t = fixture(text(segments))
    data = dict(action="report", sources=[a,b], intent=dict(kind="recall",request=q,
                 update="none",no_ask=False,no_infer=False),
                 format=dict(items=["MX-12","HT-83"],count=2,separator=", "))
    answer, log, calls = ask_case(t, data, segments, YES, FIELDS)
    assert answer == "MX-12, HT-83" and log["relocation"]["status"] == "accepted"
    assert calls[-1][1]["lessons"] == [a,b] and not t.intent.teaching


def test_excluded_suggestion_not_in_lessons():
    intro = "The guide suggested pink."
    parts = split(("excluded", intro), ("lesson", FACT), ("request", Q))
    data = dict(action="report", sources=[FACT], value="lilac",
                intent=dict(kind="recall", update="none", request=Q))
    t = fixture(text(parts))
    answer, _, calls = ask_case(t, data, parts, YES,
        dict(direct=True, quote=FACT, answer="lilac", qualified=False, ready=True),
        dict(same_subject=True, same_relation=True, same_value=True, scope_complete=True))
    assert answer == "lilac" and calls[-1][1]["lessons"] == [FACT]


def test_hint_not_permission():
    log = audit()
    _, detected = asyncio.run(languages.resolve(Checks(dict(LANG, mixed="true")), Q, log))
    assert not log["mixed_hint"] and not detected.prohibit_inference


RULE = "If a pass is round and it is not expired, that pass is valid."
F = ["Pass Uno is round.", "It is not expired."]
QUERY = "Is Pass Uno valid?"
FRAME = dict(family="R2", rule=RULE, facts=F, nodes=[], operation="",
             parts=["a pass is round", "it is not expired", "that pass is valid"],
             premises=["Pass Uno is round","It is not expired"], entity="Pass Uno",
             rule_subjects=["a pass","it","that pass"], fact_subjects=["Pass Uno","It"])
CHECK = dict(explicit_type=True,same_entity=True,unique_reference=True,
             full_conditions=True,sufficient=True,unchanged=True)
VERDICT = dict(authorized=True, entails=True, complete=True, relevant=True)


def exercise(frame, *items, policy="a", ban=False, request=QUERY):
    t = fixture(request, frame["rule"], *frame["facts"], strategy=policy)
    t.intent = Intent("relation", request, "none", "", False, False, evidence="rule")
    t.proof_family = frame["family"]
    t.prohibit_inference = ban
    log = audit()
    ask = Checks(*([] if policy=="b" or ban else [frame,*items]))
    result = asyncio.run(proof.recover(t, ask, log))
    assert not ask.items
    return t, result, log["proof"]


@pytest.mark.parametrize("policy",["a","ab"])
def test_bound_pronoun_in_one_step(policy):
    t, result, info = exercise(FRAME,CHECK,VERDICT,policy=policy)
    assert result.startswith("[inferred] Pass Uno is valid")
    assert t.conclusion[1]==[RULE,*F] and info["bound"] and info["status"]=="accepted"


@pytest.mark.parametrize("key",list(CHECK))
def test_no_inference_after_subject_veto(key):
    t, result, info = exercise(FRAME,dict(CHECK, **{key:False}))
    assert result==t.hold and info["binding_failure"]=="subject_veto"


@pytest.mark.parametrize("policy,ban", [("b",False),("a",True),("ab",True)])
def test_permission_before_binding(policy,ban):
    t, result, info = exercise(FRAME,policy=policy,ban=ban)
    assert result==t.hold and info["status"]=="policy"


@pytest.mark.parametrize("clause", ["It is expired","It might be valid","It has no known expiry"])
def test_polarity_and_unknown_not_equivalent(clause):
    frame=dict(FRAME,facts=[F[0],clause+"."],premises=[FRAME["premises"][0],clause])
    t, result, info = exercise(frame)
    assert result==t.hold and info["status"] in ("source_guard","binding")


@pytest.mark.parametrize("key", list(VERDICT))
def test_failure_retains_verdict_and_location(key):
    t, result, info = exercise(FRAME,CHECK,dict(VERDICT,**{key:False},failure="subject",source_index=2))
    assert result==t.hold and info["failed_checks"]==[key] and info["failure_row"]==2


def test_r3_review_reconstructable_only_in_synthetic_diagnostic():
    frame=dict(family="R3",rule="Todos los discos tienen marcas.", facts=["Paz es un disco."],
               nodes=["Paz"],parts=["discos","tienen marcas","disco"],operation="")
    memory=MemoryTrace(1,1,"test")
    memory.synthetic={}
    token=trace.start(memory)
    try:
        t, result, info=exercise(frame,dict(VERDICT,complete=False,failure="scope",source_index=0),
                                 request="¿Qué tiene Paz?")
        assert result==t.hold and info["failed_checks"]==["complete"]
        assert "Paz" not in json.dumps(info)
        report=memory.synthetic["validation"]
        assert report["proposed_claim"]["text"]=="Paz tienen marcas"
        assert len(report["sentences"])==2 and report["binding"]["parts"][1]
    finally:
        trace.stop(token)


def test_rejection_does_not_commit_prepared_fact(db_env):
    outputs = [dict(LANG, mixed=True), response(), choice(), YES, dict(observation=True),
               PICK, dict(GOOD, unique=False)]
    _, messages, records, facts = run_case(outputs, "agent", "b", [text(choice())])
    assert messages[-1][1] == "I can't confirm that yet."
    assert not facts and not records[0][1].get("written_id")
    assert not json.loads(records[0][0])["length"]


def test_invalid_write_cannot_supply_answer(db_env):
    outputs = [LANG, response(), choice(), YES, dict(observation=False)]
    _, messages, records, facts = run_case(outputs, "session", "ab", [text(choice())])
    assert messages[-1][1] == "I can't confirm that yet."
    assert not facts and records[0][0] is None
    assert records[0][1]["validation"]["hold_reason"] == "unapproved_update"


def test_changed_subject_needs_independent_confirmation():
    frame = dict(FRAME, facts=[F[0], "Pass Dos is not expired."],
                 premises=[FRAME["premises"][0], "Pass Dos is not expired"],
                 fact_subjects=["Pass Uno","Pass Dos"])
    t, result, info = exercise(frame, dict(CHECK, same_entity=False))
    assert result == t.hold and info["binding_failure"] == "subject_veto"


def test_only_teacher_evidence_binds_subject():
    t, result, info = exercise(dict(FRAME, entity="Unknown"))
    assert result == t.hold and info["binding_failure"] == "entity_not_in_request"


def test_no_necessary_condition_reversed():
    t, result, info = exercise(dict(FRAME,rule="Only if a pass is round and it is not expired, that pass is valid."))
    assert result == t.hold and info["status"] == "source_guard"


def test_invalid_permission_never_repaired():
    data = response()
    data["intent"]["no_infer"] = "false"
    t = fixture(text(choice()))
    result, log, _ = ask_case(t, data)
    assert result == t.hold and log["current_evidence"]["status"] == "invalid_flags"


def test_no_diagnostic_effect_on_binding_and_commit(db_env, monkeypatch):
    from backend import teaching_audit
    outputs = [LANG, response(), choice(), YES, dict(observation=True), PICK, GOOD]
    monkeypatch.setattr(teaching_audit, "_DETAILS", False)
    before = run_case(outputs,"session","a",[text(choice())])
    monkeypatch.setattr(teaching_audit, "_DETAILS", True)
    assert before == run_case(outputs,"session","a",[text(choice())])


def test_long_rule_must_include_exception():
    source = "Except for the sheets on loan, all the pages with red borders require seals."
    request = "Repeat the rule with its exception."
    parts = split(("lesson",source),("request",request))
    t = fixture(text(parts))
    data = dict(action="report", text=source, sources=[source],
                intent=dict(kind="recall",update="none",request=request))
    result, _, _ = ask_case(t, data, parts, YES, dict(
        direct=True,quote=source,answer=source,qualified=True,ready=True))
    assert result == source


def test_source_reuse_cannot_enable_inference_in_b():
    q = "Apply the rule to the cabinet."
    parts = split(("lesson", FACT),("request",q))
    t = fixture(text(parts), strategy="b")
    candidate = dict(action="apply", family="R2", facts=[FACT], rule=FACT,
        intent=dict(kind="relation", request=q, update="teach", teaching=FACT,
                    evidence="rule",no_infer=False,no_ask=False))
    result, _, _ = ask_case(t,candidate,parts,YES)
    assert result==t.hold and not t.proof_family
