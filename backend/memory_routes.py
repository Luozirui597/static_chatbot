"""Local researcher controls for independent learners and reviewed imports."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend import config
from backend.agent_memory import default_agent, eligible, invalidate_context, learn
from backend.database import get_db
from backend.knowledge.units import visible_text
from backend.models import AgentKnowledge as Fact, LearnerAgent, Message, SessionMemory
from backend.teaching_intent import Intent


class NewAgent(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class ImportItem(BaseModel):
    session_id: int = Field(strict=True, gt=0, le=2**53-1)
    message_id: int = Field(strict=True, gt=0, le=2**53-1)
    excerpt: str = Field(min_length=1, max_length=4000)
    model_config = ConfigDict(extra="forbid")


def _admin():
    if not config.MEMORY_ADMIN_ENABLED:
        raise HTTPException(403, "Memory management is disabled for this experiment.")


def _require(db, agent_id):
    if not 0 < agent_id < 2**63 or db.get(LearnerAgent, agent_id) is None:
        raise HTTPException(404, "Agent not found.")


def _info(agent):
    return {"id": agent.id, "name": agent.name}


def memory_routes(service):
    router = APIRouter(prefix="/api/agents")
    manage = APIRouter(dependencies=[Depends(_admin)])

    @router.get("")
    def options(db: Session = Depends(get_db)):
        agents = []
        if config.MEMORY_ADMIN_ENABLED or config.MEMORY_MODE in (None, "agent"):
            default_agent(db)
            db.commit()
            stmt = select(LearnerAgent).order_by(LearnerAgent.id)
            if config.locked_learner_id():
                stmt = stmt.where(LearnerAgent.id == config.locked_learner_id())
            agents = [_info(x) for x in db.scalars(stmt)]
        return dict(agents=agents, locked_mode=config.MEMORY_MODE,
                    locked_agent_id=config.locked_learner_id(),
                    can_manage=config.MEMORY_ADMIN_ENABLED)

    @router.post("", status_code=201, dependencies=[Depends(_admin)])
    def create(request: NewAgent, db: Session = Depends(get_db)):
        default_agent(db)
        agent = LearnerAgent(name=request.name)
        db.add(agent)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, "Choose another name for this learner.") from None
        return _info(agent)

    @manage.get("/{agent_id}/memory")
    def inspect(agent_id: int, db: Session = Depends(get_db)):
        _require(db, agent_id)
        rows = db.scalars(select(Fact).where(
            Fact.agent_id == agent_id, Fact.status.notin_(["forgotten", "reset"])
        ).order_by(Fact.id.desc()))
        return [dict(id=x.id, text=visible_text(x), status=x.status, kind=x.kind,
                     session_id=x.source_session_id, message_id=x.source_message_id,
                     origin=x.origin, learned_at=x.learned_at) for x in rows]

    @manage.delete("/{agent_id}/memory/{entry_id}")
    async def forget(agent_id: int, entry_id: int, db: Session = Depends(get_db)):
        async with service.agent_locks.session_lock(agent_id):
            _require(db, agent_id)
            item = db.get(Fact, entry_id) if 0 < entry_id < 2**63 else None
            if not item or item.agent_id != agent_id:
                raise HTTPException(404, "Memory not found.")
            item.status = "forgotten"
            invalidate_context(db, agent_id)
            db.commit()
            return {"forgotten": entry_id}

    @manage.post("/{agent_id}/reset")
    async def reset(agent_id: int, db: Session = Depends(get_db)):
        async with service.agent_locks.session_lock(agent_id):
            _require(db, agent_id)
            db.execute(update(Fact).where(Fact.agent_id == agent_id).values(status="reset"))
            invalidate_context(db, agent_id)
            db.commit()
            return {"reset": agent_id}

    @manage.post("/{agent_id}/import", status_code=201)
    async def import_item(agent_id: int, request: ImportItem, db: Session = Depends(get_db)):
        async with service.agent_locks.session_lock(agent_id):
            _require(db, agent_id)
            row = db.get(Message, request.message_id)
            if (not row or row.session_id != request.session_id or row.role != "user"
                    or row.interaction_mode_snapshot != "receive_teaching"
                    or db.get(SessionMemory, request.session_id) is not None):
                raise HTTPException(422, "Choose a teacher message from a legacy chat.")
            text = request.excerpt.strip()
            if not eligible(text) or not any(
                part.strip() == text for part in [row.content, *row.content.splitlines()]
            ):
                raise HTTPException(422, "Choose a complete teaching statement without a question.")
            intent = Intent("none", "", "teach", text, True, True)
            entry = learn(db, agent_id, row, intent, origin="manual")
            if not entry:
                raise HTTPException(422, "Unable to verify the selected teaching.")
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                raise HTTPException(409, "This teaching was already imported.") from None
            return {"id": entry.id, "status": entry.status}

    router.include_router(manage)
    return router
