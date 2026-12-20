"""Production routes with a deterministic API profile and a fresh SQLite file."""
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import backend.main as main
from backend import config
from backend.chat_service import ChatService
from backend.database import create_database_engine, create_tables, get_db
from backend.models import ChatSession, Message, TeachingMemoryRecord, SessionMemory
from backend.teaching_strategies import PRODUCTION_TEACHING_STRATEGIES

FACT = "The museum code is ZEL42."
QUESTION = "What is the museum code?"


class Model:
    def __init__(self):
        self.calls = []
        self.answer = None

    async def generate(self, messages, **kwargs):
        self.calls.append(messages)
        return self.answer


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MEMORY_MODE", None)
    monkeypatch.setattr(config, "MEMORY_ADMIN_ENABLED", True)
    engine = create_database_engine("sqlite:///" + str(tmp_path / "memory.db"))
    create_tables(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    model = Model()

    def restart():
        monkeypatch.setattr(main, "chat_service", ChatService(
            model, receive_teaching_strategies=PRODUCTION_TEACHING_STRATEGIES))

    def connect():
        with factory() as db:
            yield db
    restart()
    main.app.dependency_overrides[get_db] = connect
    try:
        with TestClient(main.app) as http:
            def create(mode="agent", agent_id=None):
                payload = {"memory_mode": mode, "agent_id": agent_id}
                response = http.post("/api/sessions", json=payload)
                assert response.status_code == 201, response.text
                assert response.json()["memory_mode"] == mode
                return response.json()["id"]

            def send(sid, message=QUESTION, update="none", value="ZEL42", source=FACT, **edits):
                query = update == "none"
                intent = dict(kind="recall" if query else "none", update=update,
                              request=message if query else "", no_ask=False, no_infer=False, **edits)
                model.answer = json.dumps(dict(action="report" if query else "ack",
                                               intent=intent, value=value, sources=[source]))
                response = http.post(f"/api/sessions/{sid}/messages", json={"message":message})
                assert response.status_code == 200, response.text
                data = response.json()
                for field in ("memory_mode_snapshot", "agent_id_snapshot"):
                    assert data["user_message"][field] == data["assistant_message"][field]
                return data["assistant_message"]["content"]

            yield http, create, send, model, factory, restart
    finally:
        main.app.dependency_overrides.pop(get_db)
        engine.dispose()


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_shared_recall_after_restart_and_delete(lab, arm):
    http, create, send, model, factory, restart = lab
    s1 = create()
    send(s1, FACT, "teach")
    assert http.delete(f"/api/sessions/{s1}").is_success
    restart()
    s2 = create()
    http.patch(f"/api/sessions/{s2}/teaching-strategy", json={"teaching_strategy":arm}).raise_for_status()
    assert send(s2) == "ZEL42"
    assert "Understood." not in model.calls[-1][1]["content"]
    rows = http.get(f"/api/sessions/{s2}/messages").json()
    assert len(rows) == 2
    for row in rows:
        assert row["teaching_strategy_snapshot"] == arm
        assert row["agent_id_snapshot"] == 1 and row["memory_mode_snapshot"] == "agent"
    with factory() as db:
        audit = json.loads(db.get(TeachingMemoryRecord, rows[0]["id"]).retrieval)
        assert audit["agent_sources"][0]["session_id"] == s1
        assert db.get(SessionMemory, s1) is None


@pytest.mark.parametrize("mode", ["agent", "session", "disabled"])
def test_same_chat_and_other_chat_matrix(lab, mode):
    http, create, send, model, factory, restart = lab
    a, b = create(mode), create(mode)
    send(a, FACT, "teach")
    for sid, expected in [(a, mode != "disabled"), (b, mode == "agent")]:
        assert (send(sid) == "ZEL42") == expected
        assert (FACT in json.dumps(model.calls[-1][1:])) == expected
        if mode == "disabled":
            assert len(model.calls[-1]) == 2
    if mode != "agent":
        assert send(create()) != "ZEL42"


def test_separate_learners_and_conflicting_facts(lab):
    http, create, send, model, *_ = lab
    a = create()
    second = http.post("/api/agents", json={"name":"Student 2"}).json()["id"]
    b = create(agent_id=second)
    send(a, FACT, "teach")
    assert send(b) != "ZEL42"
    assert FACT not in json.dumps(model.calls[-1][1:])
    send(b, "The museum code is RAA9.", "teach")
    assert send(create()) == "ZEL42"
    send(create(), "The museum code is OTHER.", "teach")
    assert send(a) != "ZEL42"
    assert {x["status"] for x in http.get("/api/agents/1/memory").json()} == {"conflict"}
    assert http.delete(f"/api/agents/{second}/memory/1").status_code == 404


def test_correct_then_withdraw_across_chats(lab):
    http, create, send, model, *_ = lab
    a, b = create(), create()
    send(a, FACT, "teach")
    change = "Replace ZEL42 with CRANE."
    send(b, change, "correct", retired="ZEL42", replacement="CRANE")
    assert send(a, source=change, value="CRANE") == "CRANE"
    assert FACT not in model.calls[-1][1]["content"]
    send(create(), "I withdraw CRANE.", "withdraw", retired="CRANE")
    assert send(a, source=change, value="CRANE") != "CRANE"
    assert "CRANE" not in json.dumps(model.calls[-1][1:])
    assert [x["status"] for x in http.get("/api/agents/1/memory").json()] == [
        "withdrawn", "withdrawn", "superseded"]


def test_forget_and_reset_also_clear_local_context(lab):
    http, create, send, model, *_ = lab
    a, b = create(), create()
    send(a, FACT, "teach")
    send(b, "The clinic label is Jade.", "teach")
    assert http.delete("/api/agents/1/memory/1").is_success
    assert send(a) != "ZEL42"
    assert FACT not in json.dumps(model.calls[-1][1:])
    assert send(a, "What is the clinic label?", value="Jade", source="The clinic label is Jade.") == "Jade"
    assert http.post("/api/agents/1/reset").is_success
    for sid in (a,b,create()):
        assert send(sid) != "ZEL42"
        assert len(model.calls[-1]) == 2
    assert http.get("/api/agents/1/memory").json() == []


@pytest.mark.parametrize("mode", ["disabled", "session", "agent"])
def test_server_enforces_experiment_mode(lab, monkeypatch, mode):
    http, create, *_ = lab
    other = "disabled" if mode != "disabled" else "agent"
    old = create(other)
    monkeypatch.setattr(config, "MEMORY_MODE", mode)
    monkeypatch.setattr(config, "MEMORY_ADMIN_ENABLED", False)
    assert http.post("/api/sessions",json={"memory_mode":other}).status_code == 409
    assert http.post("/api/sessions").json()["memory_mode"] == mode
    assert http.post(f"/api/sessions/{old}/messages",json={"message":QUESTION}).status_code == 409
    assert http.get("/api/agents/1/memory").status_code == 403
    assert http.post("/api/agents/1/reset").status_code == 403
    assert http.get("/api/agents").json()["locked_mode"] == mode


def test_explicit_legacy_import_only(lab):
    http, create, send, model, factory, _ = lab
    a = create()
    with factory() as db:
        old = ChatSession(title="old")
        db.add(old)
        db.flush()
        m = Message(session_id=old.id, role="user", content=FACT, interaction_mode_snapshot="receive_teaching")
        db.add(m)
        db.commit()
    assert send(a) != "ZEL42"
    payload = dict(session_id=old.id,message_id=m.id,excerpt=FACT)
    assert http.post("/api/agents/1/import",json=dict(payload,excerpt="Made up.")).status_code == 422
    assert http.post("/api/agents/1/import",json=payload).status_code == 201
    assert http.post("/api/agents/1/import",json=payload).status_code == 409
    assert send(a) == "ZEL42"


def test_no_dialogue_or_question_becomes_agent_knowledge(lab):
    http, create, send, model, *_ = lab
    a = create()
    for text in ["Hello", "What is the museum code?", "Suppose the museum code is ZEL42.",
                 "[inferred] The museum code is ZEL42.", "Yes."]:
        send(a, text, "teach")
    assert http.get("/api/agents/1/memory").json() == []
    assert send(create()) != "ZEL42"


def test_locked_learner_cannot_be_switched(lab, monkeypatch):
    http, create, *_ = lab
    aid = http.post("/api/agents", json={"name": "Other"}).json()["id"]
    other = create(agent_id=aid)
    monkeypatch.setattr(config, "MEMORY_MODE", "agent")
    monkeypatch.setattr(config, "MEMORY_ADMIN_ENABLED", False)
    options = http.get("/api/agents").json()
    assert options["locked_agent_id"] == 1
    assert [x["id"] for x in options["agents"]] == [1]
    assert http.post("/api/agents", json={"name": "New"}).status_code == 403
    assert http.post("/api/sessions", json={"agent_id": aid}).status_code == 409
    assert http.post(f"/api/sessions/{other}/messages", json={"message": QUESTION}).status_code == 409
    assert http.post("/api/sessions").json()["agent_id"] == 1


def test_same_prompt_across_memory_conditions(lab):
    http, create, send, model, *_ = lab
    prompts = []
    for mode in ("agent", "session", "disabled"):
        send(create(mode))
        prompts.append(model.calls[-1][0]["content"])
    assert len(set(prompts)) == 1


def test_default_web_api_and_explicit_session(lab, monkeypatch):
    http, create, *_ = lab
    monkeypatch.setattr(config, "LLM_MODE", "real")
    assert http.post("/api/sessions").json()["memory_mode"] == "agent"
    create("session")
    assert http.post("/api/sessions", json={"memory_mode": "invalid"}).status_code == 422
    assert http.post("/api/sessions", json={"memory_mode": "disabled", "agent_id": 1}).status_code == 409


@pytest.fixture
def structured(lab, monkeypatch):
    from backend.knowledge.grounding import EXTRACT, REVIEW
    monkeypatch.setattr(config, "TEACHING_ENGINE", "v7")
    model = lab[3]
    model.units = []
    model.read = {}
    normal = model.generate

    async def generate(messages, **kw):
        prompt = messages[0]["content"]
        if prompt in (EXTRACT, REVIEW):
            model.calls.append(messages)
            return json.dumps({"units": model.units} if prompt == EXTRACT else model.read)
        return await normal(messages, **kw)

    monkeypatch.setattr(model, "generate", generate)
    return lab


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
@pytest.mark.parametrize("mode", ["agent", "session", "disabled"])
def test_v7_scope_matrix(structured, arm, mode):
    http, create, send, model, factory, restart = structured
    a, b = create(mode), create(mode)
    for sid in (a, b):
        http.patch(f"/api/sessions/{sid}/teaching-strategy",
                   json={"teaching_strategy": arm}).raise_for_status()
    send(a, FACT, "teach")
    model.read = dict(answer="ZEL42", quote=FACT, direct=True, qualified=False)
    for sid, allowed in ((a, mode != "disabled"), (b, mode == "agent")):
        assert (send(sid) == "ZEL42") == allowed
    msg = http.get(f"/api/sessions/{a}/messages").json()[0]
    assert "-v7.0" in msg["prompt_version_snapshot"]
    with factory() as db:
        details = json.loads(db.get(TeachingMemoryRecord, msg["id"]).retrieval)
        assert details["engine"] == "v7"
        if mode == "disabled":
            assert "units" not in details
            assert len(model.calls) == 3


@pytest.mark.parametrize("withdraw", [False, True])
def test_partial_edit_after_restart(structured, withdraw):
    http, create, send, model, factory, restart = structured
    a, b = create(), create()
    neighbor = "Rain falls at dusk"
    first = "The museum code is ZEL42"
    lesson = first + ", and " + neighbor + "."
    model.units = [
        dict(quote=first, subject="museum", relation="code", value="ZEL42", qualified=False),
        dict(quote=neighbor, subject="Rain", relation="falls at", value="dusk", qualified=False)]
    send(a, lesson, "teach")
    restart()
    update = "I withdraw ZEL42." if withdraw else "Replace ZEL42 with CRANE."
    send(b, update, "withdraw" if withdraw else "correct", retired="ZEL42",
         replacement="" if withdraw else "CRANE")
    restart()
    for sid in [a, create()]:
        model.read = dict(answer="dusk", quote=neighbor, direct=True, qualified=False)
        assert send(sid, "When does rain fall?", value="dusk", source=neighbor) == "dusk"
        assert lesson not in json.dumps(model.calls[-1])
    if not withdraw:
        model.read = dict(answer="CRANE", quote=update, direct=True, qualified=False)
        assert send(a, value="CRANE", source=update) == "CRANE"
    items = http.get("/api/agents/1/memory").json()
    assert items[-1]["text"] == neighbor


def test_unresolved_change_never_claims_success(structured):
    http, create, send, model, *_ = structured
    source = FACT + " The hall is open."
    a = create()
    send(a, source, "teach")
    reply = send(create(), "Replace ZEL42 with FLY.", "correct", retired="ZEL42", replacement="FLY")
    assert reply == "I can't confirm that yet."
    rows = http.get("/api/agents/1/memory").json()
    assert [row["status"] for row in rows] == ["unresolved", "active"]
    assert rows[1]["text"] == source
