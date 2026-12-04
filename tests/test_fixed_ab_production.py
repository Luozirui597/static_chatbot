"""Production-entry tests for selectable teaching strategies using only a fake model call."""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

import backend.main as main_module
from backend.chat_service import (
    SYSTEM_PROMPT,
    ChatService,
    FrozenReceiveTeachingPolicy,
)
from backend.database import create_database_engine, create_tables, get_db
from backend.models import ChatSession, Message
from backend.teaching_strategies import (
    PRODUCTION_TEACHING_STRATEGIES,
    get_teaching_prompt,
    get_teaching_prompt_version,
)


@pytest.fixture
def production_client(tmp_path, monkeypatch):
    """Keep the actual production service; isolate SQLite and spy on generate."""
    engine = create_database_engine(f"sqlite:///{tmp_path / 'production.db'}")
    factory = sessionmaker(
        bind=engine, autoflush=False, expire_on_commit=False
    )
    calls = []

    def override_get_db():
        with factory() as db:
            yield db

    async def generate(messages, **kwargs):
        calls.append(copy.deepcopy(messages))
        return "测试回复"

    main_module.app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(
        main_module, "database_url", f"sqlite:///{tmp_path / 'production.db'}"
    )
    monkeypatch.setattr(main_module, "engine", engine)
    monkeypatch.setattr(main_module, "SessionLocal", factory)
    monkeypatch.setattr(
        main_module, "create_tables", lambda: create_tables(engine)
    )
    # This is the only business replacement: the production ChatService,
    # routes, profile registry, and strategy selection remain intact.
    monkeypatch.setattr(
        main_module.chat_service._profiles.default.client, "generate", generate
    )
    try:
        with TestClient(main_module.app) as client:
            yield client, factory, calls
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _seed_old_session(factory, strategy="b"):
    profile = main_module.chat_service._profiles.default
    with factory() as db:
        chat_session = ChatSession(
            title="Existing chat",
            llm_profile_id=profile.id,
            llm_model_snapshot=profile.model,
        )
        if strategy is not None:
            chat_session.teaching_strategy = strategy
        db.add(chat_session)
        db.flush()
        for role, content in (("user", "旧教学"), ("assistant", "旧回复")):
            message = Message(
                session_id=chat_session.id,
                role=role,
                content=content,
                llm_profile_id_snapshot=profile.id,
                llm_profile_kind_snapshot=profile.kind,
                llm_model_snapshot=profile.model,
                interaction_mode_snapshot="receive_teaching",
                prompt_version_snapshot="old-b-prompt",
            )
            message.teaching_strategy_snapshot = strategy
            db.add(message)
        db.commit()
        return chat_session.id


def _stored_state(factory, session_id):
    with factory() as db:
        chat_session = db.get(ChatSession, session_id)
        messages = db.execute(
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.id)
        ).scalars().all()
        return (
            chat_session.teaching_strategy,
            chat_session.updated_at,
            [
                (
                    message.id,
                    message.interaction_mode_snapshot,
                    message.teaching_strategy_snapshot,
                    message.prompt_version_snapshot,
                )
                for message in messages
            ],
        )


@pytest.mark.parametrize("stored, effective", [
    ("a", "a"), ("b", "b"), ("ab", "ab"), ("baseline", "ab"), (None, "ab"),
])
def test_existing_sessions_resume_with_effective_strategy(production_client, stored, effective):
    client, factory, calls = production_client
    sid = _seed_old_session(factory, stored)
    before = _stored_state(factory, sid)
    for session in (client.get(f"/api/sessions/{sid}").json(), client.get("/api/sessions").json()[0]):
        assert session["teaching_strategy"] == effective
        assert session["teaching_strategy_switchable"] is True
    response = client.post(f"/api/sessions/{sid}/messages", json={"message": "请根据已教内容回答。"})
    assert response.status_code == 200, response.text
    for key in ("user_message", "assistant_message"):
        assert response.json()[key]["teaching_strategy_snapshot"] == effective
        assert response.json()[key]["prompt_version_snapshot"] == get_teaching_prompt_version(effective) + "+l1-zh"
    assert calls[-1][0]["content"].startswith(get_teaching_prompt(effective).rstrip())
    after = _stored_state(factory, sid)
    assert after[0] == before[0]
    assert after[2][:2] == before[2]
    history = client.get(f"/api/sessions/{sid}/messages").json()
    assert [row["teaching_strategy_snapshot"] for row in history] == [stored, stored, effective, effective]


def test_production_switch_and_reload(production_client):
    client, factory, calls = production_client
    created = client.post("/api/sessions")
    assert created.status_code == 201, created.text
    sid = created.json()["id"]
    assert created.json()["teaching_strategy"] == "ab"
    with factory() as db:
        assert db.get(ChatSession, sid).teaching_strategy == "ab"
    for strategy in ("a", "b", "ab"):
        url = f"/api/sessions/{sid}"
        response = client.patch(url + "/teaching-strategy", json={"teaching_strategy": strategy})
        assert response.status_code == 200, response.text
        assert client.get(url).json()["teaching_strategy"] == strategy
        send = client.post(url + "/messages", json={"message": "请确认已教内容。"})
        assert send.status_code == 200, send.text
        assert calls[-1][0]["content"].startswith(get_teaching_prompt(strategy).rstrip())
    assert client.patch(url + "/teaching-strategy", json={"teaching_strategy": "baseline"}).status_code == 422
    history = client.get(url + "/messages").json()
    assert [row["teaching_strategy_snapshot"] for row in history] == ["a", "a", "b", "b", "ab", "ab"]


def test_actual_production_service_returns_404_for_missing_session(
    production_client,
):
    client, _factory, calls = production_client

    for strategy in ("a", "b", "ab"):
        response = client.patch(
            "/api/sessions/999999/teaching-strategy",
            json={"teaching_strategy": strategy},
        )
        assert response.status_code == 404, response.text
        assert response.json()["detail"] == "Session not found"
    assert calls == []
    assert client.get("/api/sessions").json() == []


@pytest.mark.parametrize("label", ["[inferred]", "`[inferred]`"])
def test_actual_production_service_preserves_exact_inferred_label(
    production_client, monkeypatch, label
):
    client, factory, calls = production_client
    reply = f"根据两条事实和已教规则，可以推出松塔联络灯标。{label}"

    async def generate(messages, **kwargs):
        calls.append(copy.deepcopy(messages))
        return reply

    monkeypatch.setattr(
        main_module.chat_service._profiles.default.client, "generate", generate
    )
    created = client.post("/api/sessions")
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    response = client.post(
        f"/api/sessions/{session_id}/messages",
        json={"message": "请根据已教规则完成一步推导。"},
    )
    assert response.status_code == 200, response.text
    assistant = response.json()["assistant_message"]
    assert assistant["content"] == reply
    assert assistant["teaching_strategy_snapshot"] == "ab"
    with factory() as db:
        saved = db.scalars(
            select(Message).where(
                Message.session_id == session_id,
                Message.role == "assistant",
            )
        ).one()
        assert saved.content == reply
        assert saved.teaching_strategy_snapshot == "ab"


def test_actual_production_service_preserves_corrective_and_legacy_chat(
    production_client,
):
    client, factory, calls = production_client
    session_id = _seed_old_session(factory)

    switched = client.patch(
        f"/api/sessions/{session_id}/interaction-mode",
        json={"interaction_mode": "corrective"},
    )
    assert switched.status_code == 200, switched.text
    assert switched.json()["session"]["teaching_strategy"] == "b"
    assert switched.json()["session"]["teaching_strategy_switchable"] is False

    corrective = client.post(
        f"/api/sessions/{session_id}/messages",
        json={"message": "请纠正下面的内容。"},
    )
    assert corrective.status_code == 200, corrective.text
    for key in ("user_message", "assistant_message"):
        assert corrective.json()[key]["interaction_mode_snapshot"] == "corrective"
        assert corrective.json()[key]["teaching_strategy_snapshot"] is None
        assert corrective.json()[key]["prompt_version_snapshot"] == "corrective-v1"
    with factory() as db:
        assert db.get(ChatSession, session_id).teaching_strategy == "b"

    before_sessions = client.get("/api/sessions").json()
    legacy = client.post("/api/chat", json={"message": "legacy chat"})
    assert legacy.status_code == 200, legacy.text
    assert legacy.json()["reply"] == "测试回复"
    assert calls[-1][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert client.get("/api/sessions").json() == before_sessions


def test_selectable_production_configuration_is_valid_and_exclusive():
    with pytest.raises(ValueError, match="supported"):
        ChatService(object(), receive_teaching_strategies=("invalid",))
    with pytest.raises(ValueError, match="exclusive"):
        ChatService(
            object(),
            receive_teaching_strategies=PRODUCTION_TEACHING_STRATEGIES,
            frozen_receive_teaching_policy=FrozenReceiveTeachingPolicy(
                system_prompt="frozen", prompt_version="frozen-v1"
            ),
        )


@pytest.mark.parametrize("second_valid", [True, False])
def test_english_followup_after_chinese_teaching(production_client, monkeypatch, second_valid):
    client, _, _ = production_client
    sid = client.post("/api/sessions").json()["id"]
    url = f"/api/sessions/{sid}/messages"
    assert client.post(url, json={"message": "松塔联络石桥。"}).status_code == 200
    english = 'Because you taught that "松塔" links to "石桥".'
    replies = iter(["这是未通过的回复。", english if second_valid else "这仍然是中文。"])
    calls = []

    async def generate(messages, **kwargs):
        calls.append(copy.deepcopy(messages))
        return next(replies)

    monkeypatch.setattr(main_module.chat_service._profiles.default.client, "generate", generate)
    response = client.post(url, json={"message": "why?"})
    assert len(calls) == 2
    assert calls[0][1:] == calls[1][1:]
    assert "松塔联络石桥" in calls[0][1]["content"]
    assert calls[0][-1]["content"] == "why?"
    assert all("这是未通过的回复" not in row["content"] for row in calls[1])
    history = client.get(url).json()
    assert [row["role"] for row in history[2:]] == (["user", "assistant"] if second_valid else ["user"])
    assert history[2]["prompt_version_snapshot"].endswith("+cs2+l1-en")
    if second_valid:
        assert response.status_code == 200
        assert history[-1]["content"] == english
    else:
        assert response.status_code == 502

def test_repeated_english_questions_keep_chinese_teaching_context(production_client, monkeypatch):
    client, _, _ = production_client
    url = f"/api/sessions/{client.post('/api/sessions').json()['id']}/messages"
    assert client.post(url, json={"message": "规则和事实都在本图内成立。"}).status_code == 200

    answers = iter(["Because the rule applies.", "因为规则成立。", "Both facts satisfy the rule.",
                    "The rule applies within this graph."])

    async def generate(messages, **kwargs):
        return next(answers)

    monkeypatch.setattr(main_module.chat_service._profiles.default.client, "generate", generate)
    for question in ("why?", "why", "How so?"):
        response = client.post(url, json={"message": question})
        assert response.status_code == 200, response.text
        assert response.json()["assistant_message"]["prompt_version_snapshot"].endswith("+cs2+l1-en")
    saved = client.get(url).json()[2:]
    assert [m["content"] for m in saved] == [
        "why?", "Because the rule applies.", "why", "Both facts satisfy the rule.",
        "How so?", "The rule applies within this graph.",
    ]
