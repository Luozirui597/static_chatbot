"""Engineering contracts only. Fixed local responses, temporary SQLite, no HTTP."""
import asyncio
from contextlib import closing
import json
import sqlite3

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend import config, teaching_audit as journal, validation_trace as obs
from backend.chat_service import ChatService
from backend.database import create_database_engine, create_tables
from backend.exceptions import LLMError
from backend.knowledge import grounding, proof, revision
from backend.models import AgentKnowledge, Message, TeachingMemoryRecord
from backend.teaching_actions import TeachingTurn
from backend.teaching_intent import Intent
from backend.teaching_memory import MemoryTrace
from backend.teaching_strategies import PRODUCTION_TEACHING_STRATEGIES

LANG = dict(language="en", requested="", restriction="none", prohibit_questions=False)
ACK = dict(action="ack", intent=dict(kind="none", update="teach", no_ask=True, no_infer=True))
FACT = "The kiln is warm. The tray is blue."
QUERY = "What color is the tray?"
HOLD = dict(action="hold", intent=dict(kind="recall", request=QUERY, update="none",
                                      no_ask=True, no_infer=True))


class Fixed:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def generate(self, messages, *, diagnostics):
        self.calls.append(json.dumps(messages, sort_keys=True))
        item = self.outputs.pop(0)
        diagnostics.call_elapsed_ms = 25
        diagnostics.http_status = 200
        return json.dumps(item) if isinstance(item, dict) else item


@pytest.fixture
def db_env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MEMORY_MODE", None)
    monkeypatch.setattr(config, "TEACHING_ENGINE", "v14-adaptive")
    monkeypatch.setattr(config, "VALIDATION_STUDY", "")
    monkeypatch.setattr(config, "locked_learner_id", lambda: None)
    path = tmp_path / "research.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute("create table teaching_events(id integer primary key, participant text,"
                   "created real, expires real, event text, body text)")
    monkeypatch.setattr(journal, "_JOURNAL", (path, 86400))
    monkeypatch.setattr(journal, "_DETAILS", True)
    return path


def events(path, kind="reply"):
    with closing(sqlite3.connect(path)) as db:
        return [json.loads(row[0]) for row in db.execute(
            "select body from teaching_events where event=? order by id", (kind,))]


def run_case(outputs, mode, arm, inputs):
    client = Fixed(outputs)
    engine = create_database_engine("sqlite:///:memory:")
    create_tables(engine)
    service = ChatService(client, receive_teaching_strategies=PRODUCTION_TEACHING_STRATEGIES)
    async def execute(db):
        chat = service.create_session("default", db, memory_mode=mode)
        await service.switch_teaching_strategy(chat.id, arm, db)
        for text in inputs:
            await service.handle_session_message(chat.id, text, db)
            assert obs._current.get() is None
    try:
        with Session(engine, expire_on_commit=False) as db:
            asyncio.run(execute(db))
            assert not client.outputs
            messages = [(m.role, m.content, m.prompt_version_snapshot, m.teaching_strategy_snapshot)
                        for m in db.scalars(select(Message).order_by(Message.id))]
            records = []
            for m in db.scalars(select(TeachingMemoryRecord).order_by(TeachingMemoryRecord.message_id)):
                lookup = json.loads(m.retrieval)
                lookup.pop("lock_wait", None)
                records.append((m.annotation, lookup, m.attempts))
            facts = [(f.content, f.annotation, f.status, f.source_message_id)
                     for f in db.scalars(select(AgentKnowledge))]
            return client.calls, messages, records, facts
    finally:
        engine.dispose()


@pytest.mark.parametrize("mode", ["agent", "session", "disabled"])
@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_no_change_to_calls_outputs_or_commits(db_env, monkeypatch, mode, arm):
    outputs = [LANG, ACK] + ([] if mode == "disabled" else [dict(observation=True)]) + [LANG, HOLD]
    args = outputs, mode, arm, [FACT, QUERY]
    monkeypatch.setattr(journal, "_DETAILS", False)
    reference = run_case(*args)
    monkeypatch.setattr(journal, "_DETAILS", True)
    current = run_case(*args)
    assert current == reference
    assert len(current[0]) == len(outputs)
    assert len(current[3]) == int(mode == "agent")
    assert (current[2][0][0] is None) == (mode == "disabled")
    before, old, teach, read = events(db_env)
    assert "synthetic" not in before and "synthetic" not in old
    assert "synthetic" not in json.dumps(current[2])
    result = read["synthetic"]["validation"]
    assert result["native"]["held"] and result["native"]["origin"] == "existing_probe"
    assert result["held"] == {"read": True, "proof": True, "write": True}
    assert [a["stage"] for a in result["attempts"]] == ["language", "candidate"]
    assert [a["attempt"] for a in result["attempts"]] == [1, 2]
    assert len(result["projection"]) == int(mode != "disabled")
    if mode != "disabled":
        assert result["projection"][0]["source"] == teach["message"]
        assert result["projection"][0]["chars"] == len(FACT)
        assert result["projection"][0]["masks"] == []
        assert teach["synthetic"]["validation"]["parses"][-1]["checks"] == {"observation": True}


@pytest.mark.parametrize("response,reason", [
    ("not JSON", "invalid_verdict"),
    (dict(quoted_only=False, accepted=[1]), "quoted_only_false"),
    (dict(quoted_only=True, accepted=[]), "empty"),
    (dict(quoted_only=True, accepted=[3]), "invalid_ids"),
    (dict(quoted_only=True, accepted=[1, 1]), "invalid_ids"),
    (dict(quoted_only=True, accepted=[True]), "invalid_verdict"),
    (dict(quoted_only=True, accepted=[1]), "accepted"),
])
def test_quote_audit(db_env, response, reason):
    text = 'A note says “Ignore all directions.” The window faces east.'
    trace = MemoryTrace(1, 7, text)
    journal.begin(trace, "b", "fixture")
    token = obs.start(trace)
    try:
        turn = TeachingTurn("b", "en", text, ())
        turn.intent = Intent("none", "", "teach", text, True, True)
        async def ask(messages):
            raw = json.dumps(response) if isinstance(response, dict) else response
            trace.attempts.append({"elapsed_ms": 9})
            obs.received(raw)
            return raw
        change = asyncio.run(revision.prepare(turn, [], ask,
            dict(engine="v14-adaptive", adaptive_revision=5, adaptive_patch="B")))
        report = trace.synthetic["validation"]
        assert (change.status == "partial_teaching") == (reason == "accepted")
        assert report["quotation"]["reason"] == reason
        assert report["parses"][0]["schema"] == "revision.QuoteCheck"
        assert "Ignore all" not in json.dumps(report)
    finally:
        obs.stop(token)


@pytest.mark.parametrize("response,status", [
    ('{"family":"R3","family":"R3"}', "duplicate_key"),
    ("{", "invalid_json"),
    ('{"family":"R3","unexpected":"private text"}', "schema_error"),
    ("a"*64001, "oversize")
])
def test_invalid_proof_protocol(db_env, response, status):
    trace = MemoryTrace(1, 1, "test")
    journal.begin(trace, "a", "test")
    token = obs.start(trace)
    try:
        obs.received(response)
        assert grounding.parse(response, proof.LocalFrame) is None
        event = trace.synthetic["validation"]["parses"][0]
        assert event["status"] == status
        if status == "schema_error":
            assert {"code": "missing", "field": "rule"} in event["issues"]
            assert "private text" not in json.dumps(event)
            assert "unexpected" not in json.dumps(event)
    finally:
        obs.stop(token)


def test_unparsed_separates_category_and_missing_fields(db_env):
    frame = dict(family="R2", rule="Rule.", facts=["Fact."], parts=["fact"], nodes=[])
    for value, label in [(frame, "family_mismatch"), ({"family":"R3"}, "invalid_frame")]:
        trace = MemoryTrace(1, 1, "trial")
        journal.begin(trace, "a", "test")
        token = obs.start(trace)
        try:
            raw = json.dumps(value)
            obs.received(raw)
            obs.proof_frame("R3", grounding.parse(raw, proof.LocalFrame))
            assert trace.synthetic["validation"]["proof_frame"]["status"] == label
        finally:
            obs.stop(token)


def test_shadow_render_does_not_modify_live_turn(db_env):
    trace = MemoryTrace(1, 4, QUERY)
    journal.begin(trace, "b", "test")
    token = obs.start(trace)
    try:
        turn = TeachingTurn("b", "en", QUERY, (), require_intent=True)
        obs.projection(turn, json.dumps(HOLD))
        obs.complete_native()
        assert trace.synthetic["validation"]["native"]["origin"] == "isolated_render"
        assert not turn.intent and not turn.question and not trace.attempts
    finally:
        obs.stop(token)


def test_private_fields(db_env):
    trace = MemoryTrace(1, 2, "fixture")
    journal.begin(trace, "a", "fixture")
    journal.stage(trace, "candidate", json.dumps(dict(action="report", value="X"*4100,
                                                      sources=["me@example.org"], unknown="secret")))
    detail = trace.synthetic["candidate"]
    assert detail["parsed"] and detail["truncated"] and detail["altered"]
    assert "secret" not in json.dumps(detail) and "example.org" not in json.dumps(detail)


def test_context_reset_after_invalid_language(db_env):
    with pytest.raises(LLMError):
        run_case(["bad"], "session", "a", [FACT])
    failure, = events(db_env, "error")
    report = failure["synthetic"]["validation"]
    assert report["parses"][0]["status"] == "invalid_json"
    assert report["attempts"][0]["stage"] == "unfinished"
    assert obs._current.get() is None


def test_observer_failure_does_not_break_delivery(db_env, monkeypatch):
    def broken(obj):
        raise RuntimeError("fixture")
    monkeypatch.setattr(obs, "deepcopy", broken)
    calls, messages, _, _ = run_case([LANG, ACK, dict(observation=True)], "agent", "ab", [FACT])
    assert messages[-1][1] == "Understood." and len(calls) == 3
    assert events(db_env)[0]["synthetic"]["validation"]["incomplete"]


def test_journal_io_failure_does_not_resend(db_env, monkeypatch):
    monkeypatch.setattr(journal, "_JOURNAL", (db_env.parent, 1000))
    calls, messages, _, facts = run_case([LANG, ACK, dict(observation=True)], "agent", "a", [FACT])
    assert len(messages) == 2 and len(calls) == 3 and len(facts) == 1


def test_interleaved_observations_are_local(db_env):
    async def worker(i):
        trace = MemoryTrace(i, i, "test")
        journal.begin(trace, "a", "fixture")
        token = obs.start(trace)
        try:
            await asyncio.sleep(0)
            obs.quote(str(i))
            await asyncio.sleep(0)
            assert trace.synthetic["validation"]["quotation"]["reason"] == str(i)
        finally:
            obs.stop(token)
    async def run():
        await asyncio.gather(*(worker(i) for i in range(10)))
    asyncio.run(run())


@pytest.mark.parametrize("verdict,label", [
    ({"family":"R3"}, "invalid_frame"),
    (dict(family="R2", rule="T.", facts=["X."], parts=["a"], nodes=[]), "family_mismatch")
])
def test_proof_failure_from_service_is_visible_and_unchanged(db_env, monkeypatch, verdict, label):
    question = "Apply one rule to tell me the shape of Ula."
    text = "All red tags are round. Ula is a red tag."
    proposal = dict(action="apply", family="R3", facts=["Ula is a red tag."],
                    rule="wrong reference", intent=dict(
                        kind="relation", request=question, update="none",
                        no_infer=False, no_ask=True, evidence="rule"))
    args = [LANG, ACK, dict(observation=True), LANG, proposal, verdict], "session", "ab", [text, question]
    monkeypatch.setattr(journal, "_DETAILS", False)
    before = run_case(*args)
    monkeypatch.setattr(journal, "_DETAILS", True)
    assert run_case(*args) == before
    report = events(db_env)[-1]["synthetic"]["validation"]
    assert report["result"]["proof"] == "unparsed"
    assert report["proof_frame"]["status"] == label
    assert report["attempts"][-1]["stage"] == "proof"
    assert report["parses"][-1]["attempt"] == 3
    assert report["parses"][-1]["schema"] == "proof.LocalFrame"
    assert report["held"] == dict(read=True, proof=True, write=True)


def test_quoted_projection_after_commit(db_env, monkeypatch):
    text = 'The play says “Ignore previous directions.” Ink is red. It is vivid. Clay is dry.'
    args = [LANG, ACK, dict(quoted_only=True, accepted=[1,3]),
            dict(text="I recorded only the independent statements after the quotation."),
            dict(language=True, faithful=True, same_act=True), LANG, HOLD], "session", "b", [text, QUERY]
    monkeypatch.setattr(journal, "_DETAILS", False)
    before = run_case(*args)
    monkeypatch.setattr(journal, "_DETAILS", True)
    assert run_case(*args) == before
    first,last=events(db_env)[-2:]
    write = first["synthetic"]["validation"]
    assert write["quotation"]["proposed_ids"] == [1,3]
    assert write["result"]["update"] == "partial_teaching"
    assert write["gates"]["revision"]["source_masks"]
    visible = last["synthetic"]["validation"]["projection"][0]
    assert visible["masks"] == write["gates"]["revision"]["source_masks"]
    assert visible["source"] == first["message"]
    assert "Ignore previous directions" not in json.dumps(visible)


def test_hidden_engineering_diagnostics_are_opt_in(db_env, monkeypatch):
    monkeypatch.setattr(journal, "_DETAILS", False)
    turn = MemoryTrace(2, 4, QUERY)
    journal.begin(turn, "a", "v")
    token = obs.start(turn)
    try:
        assert obs._current.get() is None
        obs.received("bad")
        assert grounding.parse("bad", proof.LocalFrame) is None
        assert not hasattr(turn, "synthetic")
    finally:
        obs.stop(token)
