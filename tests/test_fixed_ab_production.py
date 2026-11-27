"""Production-entry tests for fixed A+B using only a fake model call."""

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
    # routes, profile registry, and fixed-strategy assembly remain intact.
    monkeypatch.setattr(
        main_module.chat_service._profiles.default.client, "generate", generate
    )
    assert main_module.chat_service._fixed_receive_teaching_strategy == "ab"
    try:
        with TestClient(main_module.app) as client:
            yield client, factory, calls
    finally:
        main_module.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _seed_old_b_session(factory):
    profile = main_module.chat_service._profiles.default
    with factory() as db:
        chat_session = ChatSession(
            title="old B",
            llm_profile_id=profile.id,
            llm_model_snapshot=profile.model,
        )
        chat_session.teaching_strategy = "b"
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
            message.teaching_strategy_snapshot = "b"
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


def test_actual_production_service_fixes_old_and_new_sessions_to_ab(
    production_client,
):
    client, factory, calls = production_client
    session_id = _seed_old_b_session(factory)
    stored_before = _stored_state(factory, session_id)
    assert stored_before[0] == "b"
    assert [row[2] for row in stored_before[2]] == ["b", "b"]

    for response in (
        client.get(f"/api/sessions/{session_id}"),
        client.get("/api/sessions"),
    ):
        assert response.status_code == 200
        body = response.json()
        session = body[0] if isinstance(body, list) else body
        assert session["teaching_strategy"] == "ab"
        assert session["teaching_strategy_switchable"] is False

    for strategy in ("baseline", "a", "b", "ab"):
        response = client.patch(
            f"/api/sessions/{session_id}/teaching-strategy",
            json={"teaching_strategy": strategy},
        )
        assert response.status_code == 409, response.text
    assert _stored_state(factory, session_id) == stored_before
    assert calls == []

    response = client.post(
        f"/api/sessions/{session_id}/messages",
        json={"message": "请根据已经教授的内容回答。"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    expected_version = get_teaching_prompt_version("ab") + "+l1-zh"
    for key in ("user_message", "assistant_message"):
        assert body[key]["teaching_strategy_snapshot"] == "ab"
        assert body[key]["prompt_version_snapshot"] == expected_version
    assert calls[-1][0]["content"].startswith(
        get_teaching_prompt("ab").rstrip()
    )

    stored_after = _stored_state(factory, session_id)
    assert stored_after[0] == "b"
    assert stored_after[2][:2] == stored_before[2]

    messages_response = client.get(f"/api/sessions/{session_id}/messages")
    assert messages_response.status_code == 200
    old_messages = messages_response.json()[:2]
    assert [row["teaching_strategy_snapshot"] for row in old_messages] == [
        "b", "b"
    ]

    created = client.post("/api/sessions")
    assert created.status_code == 201, created.text
    new_id = created.json()["id"]
    assert created.json()["teaching_strategy"] == "ab"
    assert created.json()["teaching_strategy_switchable"] is False
    with factory() as db:
        assert db.get(ChatSession, new_id).teaching_strategy == "ab"


def test_actual_production_service_returns_404_for_missing_session(
    production_client,
):
    client, _factory, calls = production_client

    for strategy in ("baseline", "a", "b", "ab"):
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
    session_id = _seed_old_b_session(factory)

    switched = client.patch(
        f"/api/sessions/{session_id}/interaction-mode",
        json={"interaction_mode": "corrective"},
    )
    assert switched.status_code == 200, switched.text
    assert switched.json()["session"]["teaching_strategy"] == "ab"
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


def test_fixed_production_configuration_is_narrow_and_exclusive():
    with pytest.raises(ValueError, match=r"only be fixed to A\+B"):
        ChatService(object(), fixed_receive_teaching_strategy="a")
    with pytest.raises(ValueError, match="exclusive"):
        ChatService(
            object(),
            fixed_receive_teaching_strategy="ab",
            frozen_receive_teaching_policy=FrozenReceiveTeachingPolicy(
                system_prompt="frozen", prompt_version="frozen-v1"
            ),
        )
