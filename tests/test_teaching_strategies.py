"""Production strategy API, provenance, locking and additive storage contracts."""
import asyncio
import copy

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

import backend.main as main
from backend.chat_service import ChatService
from backend.database import create_database_engine, create_tables, get_db, run_migrations
from backend.models import ChatSession, Message, ModeSwitchEvent
from backend.session_id_migration import inspect_session_schema
from backend.teaching_strategies import get_teaching_prompt, get_teaching_prompt_version
from backend.reply_language import LANGUAGE_INSTRUCTIONS


class Model:
    def __init__(self):
        self.calls = []
        self.reply = "Understood."

    async def generate(self, messages, **kwargs):
        self.calls.append(copy.deepcopy(messages))
        return self.reply


@pytest.fixture
def setup(tmp_path, monkeypatch):
    engine = create_database_engine(f"sqlite:///{tmp_path / 'strategies.db'}")
    create_tables(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    model = Model()
    service = ChatService(model)
    monkeypatch.setattr(main, "chat_service", service)

    def database():
        with factory() as db:
            yield db

    main.app.dependency_overrides[get_db] = database
    try:
        with TestClient(main.app) as client:
            yield client, factory, model, service, engine
    finally:
        main.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def create(client):
    response = client.post("/api/sessions")
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.mark.parametrize("strategy", ["baseline", "a", "b", "ab"])
def test_strategy_is_persisted_and_used_with_language_constraint(setup, strategy):
    client, factory, model, _, _ = setup
    sid = create(client)
    if strategy != "baseline":
        response = client.patch(f"/api/sessions/{sid}/teaching-strategy", json={"teaching_strategy": strategy})
        assert response.status_code == 200, response.text
        assert response.json()["session"]["teaching_strategy"] == strategy
    assert not model.calls
    assert client.get(f"/api/sessions/{sid}").json()["teaching_strategy"] == strategy
    assert client.get("/api/sessions").json()[0]["teaching_strategy"] == strategy
    response = client.post(f"/api/sessions/{sid}/messages", json={"message": "Please confirm this teaching."})
    assert response.status_code == 200, response.text
    system = model.calls[0][0]["content"]
    assert system.startswith(get_teaching_prompt(strategy, api_actions=True).rstrip())
    assert system.endswith(LANGUAGE_INSTRUCTIONS["en"] + "\n")
    assert system.count(LANGUAGE_INSTRUCTIONS["en"]) == 1
    for role in ["user", "assistant"]:
        row = response.json()[role + "_message"]
        assert row["teaching_strategy_snapshot"] == strategy
        assert row["prompt_version_snapshot"] == get_teaching_prompt_version(strategy, api_actions=True) + "+l1-en"
    with factory() as db:
        assert len(db.scalars(select(ModeSwitchEvent)).all()) == 0
        assert db.scalar(text("SELECT COUNT(*) FROM message_teaching_strategies")) == 2


def test_switch_only_changes_future_messages_and_corrective_retains_choice(setup):
    client, _, model, _, _ = setup
    sid = create(client)
    def switch(value):
        return client.patch(f"/api/sessions/{sid}/teaching-strategy", json={"teaching_strategy": value})
    def send():
        response = client.post(f"/api/sessions/{sid}/messages", json={"message": "Please confirm this teaching."})
        assert response.status_code == 200, response.text
        return response.json()
    assert switch("a").status_code == 200
    old = send()
    assert switch("b").status_code == 200
    new = send()
    assert old["assistant_message"]["teaching_strategy_snapshot"] == "a"
    assert new["assistant_message"]["teaching_strategy_snapshot"] == "b"
    assert client.patch(f"/api/sessions/{sid}/interaction-mode", json={"interaction_mode": "corrective"}).status_code == 200
    assert switch("ab").status_code == 409
    corrective = send()
    assert corrective["assistant_message"]["teaching_strategy_snapshot"] is None
    assert corrective["assistant_message"]["prompt_version_snapshot"] == "corrective-v1"
    assert client.get(f"/api/sessions/{sid}").json()["teaching_strategy"] == "b"
    assert client.patch(f"/api/sessions/{sid}/interaction-mode", json={"interaction_mode": "receive_teaching"}).status_code == 200
    assert send()["assistant_message"]["teaching_strategy_snapshot"] == "b"
    assert client.get(f"/api/sessions/{create(client)}").json()["teaching_strategy"] == "baseline"


@pytest.mark.parametrize("value", ["A", "a+b", "a\n", "", None, 1, {}, []])
def test_invalid_strategy_is_rejected_without_model_or_setting_change(setup, value):
    client, _, model, _, _ = setup
    sid = create(client)
    response = client.patch(f"/api/sessions/{sid}/teaching-strategy", json={"teaching_strategy": value})
    assert response.status_code == 422
    assert client.get(f"/api/sessions/{sid}").json()["teaching_strategy"] == "baseline"
    assert not model.calls


@pytest.mark.parametrize("strategy", ["a", "b", "ab"])
def test_wrong_language_keeps_actual_strategy_only_on_saved_user(setup, strategy):
    client, factory, model, _, _ = setup
    sid = create(client)
    client.patch(f"/api/sessions/{sid}/teaching-strategy", json={"teaching_strategy": strategy})
    model.reply = "这是错误的中文回复。"
    response = client.post(f"/api/sessions/{sid}/messages", json={"message": "Please confirm this teaching."})
    assert response.status_code == 502
    with factory() as db:
        rows = db.scalars(select(Message).where(Message.session_id == sid)).all()
        assert len(rows) == 1 and rows[0].role == "user"
        assert rows[0].teaching_strategy_snapshot == strategy
        assert rows[0].prompt_version_snapshot.endswith("+l1-en")


def test_additive_storage_accepts_old_database_and_preserves_unknown_snapshots(tmp_path):
    path = tmp_path / "old.db"
    url = f"sqlite:///{path}"
    engine = create_database_engine(url)
    create_tables(engine)
    run_migrations(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE message_teaching_strategies"))
        conn.execute(text("DROP TABLE session_teaching_strategies"))
        conn.execute(text("DELETE FROM schema_migrations WHERE version='teaching_strategies_v1'"))
        conn.execute(text("INSERT INTO chat_sessions(id,title,created_at,updated_at) VALUES (1,'old',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"))
        conn.execute(text("INSERT INTO messages(id,session_id,role,content,created_at) VALUES (1,1,'user','Original',CURRENT_TIMESTAMP)"))
    assert inspect_session_schema(url) == "current"
    run_migrations(engine)
    run_migrations(engine)
    with sessionmaker(bind=engine)() as db:
        assert db.get(ChatSession, 1).teaching_strategy == "baseline"
        assert db.get(Message, 1).teaching_strategy_snapshot is None
        assert db.get(Message, 1).content == "Original"
    assert inspect_session_schema(url) == "current"
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE session_teaching_strategies"))
        conn.execute(text("CREATE TABLE session_teaching_strategies(session_id INTEGER PRIMARY KEY,strategy TEXT)"))
    assert inspect_session_schema(url) == "unknown"
    engine.dispose()


def test_strategy_switch_waits_for_inflight_send_without_tearing_snapshots(setup):
    _, factory, _, service, _ = setup

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        class BlockingModel(Model):
            async def generate(self, messages, **kwargs):
                started.set()
                await release.wait()
                return "Understood."
        current = ChatService(BlockingModel(), lock_registry=service._lock_registry)
        with factory() as first, factory() as second:
            session = current.create_session("default", first)
            sending = asyncio.create_task(current.handle_session_message(session.id, "Please confirm.", first))
            await started.wait()
            switching = asyncio.create_task(current.switch_teaching_strategy(session.id, "ab", second))
            await asyncio.sleep(0)
            assert not switching.done()
            release.set()
            user, assistant = await sending
            assert user.teaching_strategy_snapshot == assistant.teaching_strategy_snapshot == "baseline"
            await switching
        with factory() as third:
            assert third.get(ChatSession, session.id).teaching_strategy == "ab"
    asyncio.run(scenario())


def _intent_for_fixture(content):
    """Annotate the known protocol fixtures, independent of the proposed action."""
    intent = dict(kind="none", request="", update="teach", no_ask=False, no_infer=False)
    if content == "Replace orange with white. Leave the other labels alone.":
        intent.update(update="correct", retired="orange", replacement="white")
    elif content == "I withdraw Elm and name Cedar Grove as the station instead.":
        intent.update(update="correct", retired="Elm", replacement="Cedar Grove")
    elif content == "I will not tell you.":
        intent.update(update="refuse")
    elif content in ("Yes.", "是的。", "No.", "不是。"):
        intent.update(update="confirm" if content in ("Yes.", "是的。") else "deny")
    elif "?" in content or "？" in content or content == "Repeat the revised steps only.":
        direct = content in ("What is the label now?", "Which station now?", "Repeat the revised steps only.")
        intent.update(kind="recall" if direct else "relation", request=content, update="none",
                      evidence="rule", binary="yes/no" in content or "是非" in content)
    # V6 accounts for a separate question policy independently of the task.
    if content in (_BINARY_QUERY, "松塔是否联络灯标？可以问一个是非问题。"):
        end = content.index("?" if "?" in content else "？") + 1
        intent.update(request=content[:end], qualifier=content[end:].strip(), purpose="question_policy")
    if content == "Can you answer my original question now? Explain your basis.":
        intent.update(request="Can you answer my original question now?",
                      qualifier="Explain your basis.", purpose="citation")
    return intent


@pytest.mark.parametrize("arm", ["a", "ab"])
def test_api_proposed_action_is_checked_before_saving(setup, arm):
    import json

    client, _, model, _, _ = setup
    url = f"/api/sessions/{create(client)}"
    client.patch(url + "/teaching-strategy", json={"teaching_strategy": arm}).raise_for_status()
    rule = "If X follows Y and Y follows Z, then X follows Z."
    proposal = dict(nodes=["Iris", "Lily", "Rose"], relation="follows", rule=rule)

    def send(text, action, **fields):
        model.reply = json.dumps(dict(action=action, intent=_intent_for_fixture(text), **proposal, **fields))
        response = client.post(url + "/messages", json={"message": text})
        assert response.status_code == 200, response.text
        row = response.json()["assistant_message"]
        assert row["prompt_version_snapshot"] == f"teach-{arm}-v6.0+history-context-b1+l1-en"
        assert "普通 API 教学的输出协议" in model.calls[-1][0]["content"]
        assert not any(m["role"] == "assistant" for m in model.calls[-1])
        return row["content"]

    assert send(rule + " Iris follows Lily.", "ack") == "Understood."
    query = "Does Iris follow Rose?"
    gap = send(query, "gap", missing="second", ask=True)
    assert gap.endswith("?") == (arm == "ab")
    assert "?" not in send(query, "gap", missing="second", ask=True)
    assert send("Lily follows Rose.", "infer") == "Understood."
    final = send(query, "infer")
    assert final.startswith("[inferred] Iris follows Rose.")
    rows = client.get(url + "/messages").json()
    assert rows[-1]["content"] == final
    assert rows[-3]["content"] == "Understood."
    assert len(model.calls) == 5


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_api_ordinary_fact_path_is_shared_across_strategies(setup, arm):
    import json
    from backend.teaching_strategies import API_ACTION_PROMPT

    client, _, model, _, _ = setup
    url = f"/api/sessions/{create(client)}"
    client.patch(url + "/teaching-strategy", json={"teaching_strategy": arm}).raise_for_status()

    def send(message, action, **fields):
        model.reply = json.dumps(dict(action=action, intent=_intent_for_fixture(message), **fields))
        pair = client.post(url + "/messages", json={"message": message}).raise_for_status().json()
        assert API_ACTION_PROMPT in model.calls[-1][0]["content"]
        assert not any(m["role"] == "assistant" for m in model.calls[-1])
        for row in pair.values():
            assert row["teaching_strategy_snapshot"] == arm
            assert row["prompt_version_snapshot"] == f"teach-{arm}-v6.0+history-context-b1+l1-en"
        return pair["assistant_message"]["content"]

    old = "The label is orange."
    change = "Replace orange with white. Leave the other labels alone."
    assert send(old, "ack") == "Understood."
    updated = send(change, "ack")
    assert updated == "Got it. I'll use the updated version."
    assert send("What is the label now?", "report", sources=[change], text="White.") == "White."
    saved = client.get(url + "/messages").json()
    assert [m["content"] for m in saved if m["role"] == "assistant"] == ["Understood.", updated, "White."]
    assert len(model.calls) == 3


def _conversation(setup, arm):
    import json

    client, _, model, _, _ = setup
    url = f"/api/sessions/{create(client)}"
    client.patch(url + "/teaching-strategy", json={"teaching_strategy": arm}).raise_for_status()

    def send(content, action, **data):
        model.reply = json.dumps({"action": action, "intent": _intent_for_fixture(content), **data})
        response = client.post(url + "/messages", json={"message": content})
        assert response.status_code == 200, response.text
        messages = model.calls[-1]
        assert not any(m["role"] == "assistant" for m in messages)
        history = json.loads(messages[1]["content"]) if len(messages) > 2 else {}
        return response.json()["assistant_message"]["content"], history

    return url, send


_LINK = dict(nodes=["Alpha", "Beta", "Gamma"], relation="controls",
             rule="If X controls Y and Y controls Z, then X controls Z.")
_LESSON = _LINK["rule"] + " Alpha controls Beta."
_BINARY_QUERY = "Does Alpha control Gamma? You may ask one neutral yes/no question."
_REASK = "Can you answer my original question now? Explain your basis."


@pytest.mark.parametrize("answer,confirmed", [("Yes.", True), ("No.", False)])
def test_binary_follow_up_is_bound_to_exact_premise_only(setup, answer, confirmed):
    url, send = _conversation(setup, "ab")
    send(_LESSON, "ack")
    q, _ = send(_BINARY_QUERY, "gap", missing="second", ask=True, **_LINK)
    assert q == "Is “Beta controls Gamma” correct?"
    ack, _ = send(answer, "infer", **_LINK)
    assert "?" not in ack and "[inferred]" not in ack
    reply, history = send(_REASK, "infer", **_LINK)
    assert [r["content"] for r in history["messages"]] == [_LESSON, _BINARY_QUERY, answer]
    assert history["follow_up"] == {"original_index": 2, "answers": [
        {"index": 3, "statement": "Beta controls Gamma", "confirmed": confirmed}
    ]}
    assert reply.startswith("[inferred] Alpha controls Gamma") == confirmed
    if confirmed:
        assert "Yes." in reply
    else:
        assert "confirm" in reply and "?" not in reply
    stored = setup[0].get(url + "/messages").json()
    assert stored[4]["content"] == answer
    send("I withdraw the statement that Beta controls Gamma.", "ack")
    assert "[inferred]" not in send("Does Alpha control Gamma?", "infer", **_LINK)[0]


@pytest.mark.parametrize("reply", ["Yes.", "No.", "I will not tell you.", "The sky is gray."])
def test_open_question_does_not_create_evidence_or_allow_another_request(setup, reply):
    _, send = _conversation(setup, "ab")
    send(_LESSON, "ack")
    query = "Does Alpha control Gamma?"
    q, _ = send(query, "gap", missing="second", ask=True, **_LINK)
    assert q.count("?") == 1 and "if any" in q and "controls" not in q and "Alpha" not in q
    ack, _ = send(reply, "ack")
    assert "?" not in ack
    if reply in ("Yes.", "No."):
        assert "not sure" in ack
    result, hist = send(_BINARY_QUERY, "gap", missing="second", ask=True, **_LINK)
    assert "answers" not in hist.get("follow_up", {}) and "?" not in result
    assert "[inferred]" not in send(query, "infer", **_LINK)[0]


@pytest.mark.parametrize("answer", ["Yes.", "No."])
def test_b_can_bind_only_its_actual_direct_question(setup, answer):
    _, send = _conversation(setup, "b")
    send(_LESSON, "ack")
    q, _ = send(_BINARY_QUERY, "ask", items=["Alpha", "Gamma"], relation="controls")
    assert q == "Is “Alpha controls Gamma” correct?"
    send(answer, "ack")
    reply, ctx = send(_REASK, "report", text="Beta controls Gamma.", sources=[answer])
    assert "Alpha controls Gamma" in reply and "Beta" not in reply and "[inferred]" not in reply
    assert ("false" in reply) == (answer == "No.")
    assert ctx["follow_up"]["answers"][0]["statement"] == "Alpha controls Gamma"


@pytest.mark.parametrize("boundary", ["session", "strategy", "mode", "intervening", "window"])
def test_context_expires_without_crossing_boundaries(setup, boundary):
    client = setup[0]
    url, send = _conversation(setup, "ab")
    send(_LESSON, "ack")
    question, _ = send(_BINARY_QUERY, "gap", missing="second", ask=True, **_LINK)
    assert question == "Is “Beta controls Gamma” correct?"
    if boundary == "session":
        _, send = _conversation(setup, "ab")
    elif boundary == "strategy":
        for arm in ("b", "ab"):
            client.patch(url + "/teaching-strategy", json={"teaching_strategy": arm}).raise_for_status()
    elif boundary == "mode":
        for mode in ("corrective", "receive_teaching"):
            client.patch(url + "/interaction-mode", json={"interaction_mode": mode}).raise_for_status()
    elif boundary == "intervening":
        send("The sky is gray.", "ack")
    send("Yes.", "ack")
    if boundary == "window":
        from backend.chat_service import API_TEACHING_HISTORY_MESSAGES
        # Each exchange adds two stored messages, before filtering by role.
        for i in range(API_TEACHING_HISTORY_MESSAGES // 2):
            send(f"Box {i} is blue.", "ack")
    reply, hist = send("Does Alpha control Gamma?", "infer", **_LINK)
    assert "follow_up" not in hist and "[inferred]" not in reply


def test_zh_confirmation_does_not_authorise_immediate_inference(setup):
    _, send = _conversation(setup, "ab")
    rule = "若X联络Y且Y联络Z，则X联络Z。"
    info = dict(nodes=["松塔", "石桥", "灯标"], relation="联络", rule=rule)
    send(rule + "松塔联络石桥。", "ack")
    q, _ = send("松塔是否联络灯标？可以问一个是非问题。", "gap", missing="second", ask=True, **info)
    assert q == "“石桥联络灯标”成立吗？"
    assert "[inferred]" not in send("是的。", "infer", **info)[0]
    answer, _ = send("松塔是否联络灯标？", "infer", **info)
    assert answer.startswith("[inferred] 松塔联络灯标") and "是的。" in answer


@pytest.mark.parametrize("answer", ["是的。", "不是。"])
def test_zh_b_can_repeat_a_confirmed_or_denied_fact_without_reversing_it(setup, answer):
    _, send = _conversation(setup, "b")
    send("若X联络Y且Y联络Z，则X联络Z。松塔联络石桥。", "ack")
    q, _ = send("松塔是否联络灯标？可以问一个是非问题。", "ask",
                items=["松塔", "灯标"], relation="联络")
    assert q == "“松塔联络灯标”成立吗？"
    send(answer, "ack")
    reply, _ = send("松塔是否联络灯标？", "hold")
    assert "松塔联络灯标" in reply and ("不成立" in reply) == (answer == "不是。")
    assert "成立" not in send("灯标联络松塔吗？", "hold")[0]


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_api_delivers_reordered_list_updated_value_and_exact_direct_citation(setup, arm):
    client, _, model, _, _ = setup
    url, send = _conversation(setup, arm)
    steps = "The kitchen steps in order are whisk, pour, chill."
    send(steps, "ack")
    change = "Move whisk to the end."
    send(change, "ack")
    answer, _ = send("Repeat the revised steps only.", "report", text="pour, chill, whisk",
                     sources=[steps, change])
    assert answer == "pour, chill, whisk"
    old = "The station name is Elm."
    correction = "I withdraw Elm and name Cedar Grove as the station instead."
    send(old, "ack")
    send(correction, "ack")
    for source in (correction, "name Cedar Grove as the station"):
        answer, _ = send("Which station now?", "report", text="Cedar Grove.", sources=[source])
        assert answer == "Cedar Grove."
        send("The clock is blue.", "ack")
    direct = "An independent entry states that Iris follows Rose."
    send(direct, "ack")
    answer, _ = send("Does Iris follow Rose? Cite my statement.", "report",
                     text="Yes — Iris follows Rose.", sources=[direct])
    assert direct in answer and "[inferred]" not in answer
    rows = client.get(url + "/messages").json()
    assert len(rows) == 2 * len(model.calls) == 22
    assert rows[-1]["content"] == answer and rows[5]["content"] == "pour, chill, whisk"


@pytest.mark.parametrize("arm", ["a", "b", "ab"])
def test_api_rule_application_uses_only_teacher_messages(setup, arm):
    import json

    client, _, model, _, _ = setup
    url = f"/api/sessions/{create(client)}"
    client.patch(url + "/teaching-strategy", json={"teaching_strategy": arm}).raise_for_status()

    def send(text, spec):
        model.reply = json.dumps({**spec, "intent": _intent_for_fixture(text)})
        pair = client.post(url + "/messages", json={"message": text}).raise_for_status().json()
        assert all(m["teaching_strategy_snapshot"] == arm for m in pair.values())
        assert "R2–R5" in model.calls[-1][0]["content"]
        return pair["assistant_message"]["content"]

    first = "If the fan spins, then the lamp glows."
    second = "If the lamp glows, then the gate opens."
    assert send(first + " " + second + " The fan spins.", {"action":"ack"}) == "Understood."
    spec = dict(action="apply", family="R2", rule=first, facts=["The fan spins"])
    reply = send("Does the lamp glow?", spec)
    if arm == "b":
        assert reply == "I can't confirm that yet."
    else:
        assert reply.startswith("[inferred] the lamp glows.")
    # No transitive promotion of an earlier assistant result to a premise.
    spec.update(rule=second, facts=["the lamp glows"])
    assert send("Does the gate open?", spec) == "I can't confirm that yet."
    assert client.get(url + "/messages").json()[-3]["content"] == reply
