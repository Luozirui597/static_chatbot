"""Only synthetic database fixtures and fixed, non-network replies."""
import json
from dataclasses import replace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend import config
from backend.knowledge import budget, unresolved
from backend.models import Message, MessageMemory, TeachingMemoryRecord
from backend.teaching_followups import Dialogue
from backend.teaching_memory import MemoryTrace, _Excerpt
from tests.test_adaptive_145b import lesson
from tests.test_adaptive_148b import approval
from tests.test_validation_trace import ACK, LANG, db_env, run_case

BASE = "The launch is at 08:25. The venue is Ash."
EDIT = "Correct the launch from 08:25 to 09:10."
SPAN = [BASE.index("08:25"), BASE.index("08:25")+5]


def audit(mode="agent", agent=7):
    return dict(edit_revision=2, projected_ids=[2, 4], memory_mode=mode, agent_id=agent,
                revision=dict(classified="correct", status="unresolved", exclude=True,
                              edit=dict(row=2, old=SPAN, same_field=True,
                                        failure="interval_disagreement"),
                              checks=dict(authorized=True, unique=True, independent=True, whole=False)))


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    for cls in (Message, MessageMemory, TeachingMemoryRecord):
        cls.__table__.create(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def save(db, meta=None, sid=5, agent=7, mid=6):
    db.add(Message(id=mid, session_id=sid, role="user", content="never project this"))
    db.add(MessageMemory(message_id=mid, mode="agent" if agent else "session", agent_id=agent))
    db.add(TeachingMemoryRecord(message_id=mid, source_digest="x", attempts="[]",
                                retrieval=json.dumps(meta or audit())))
    db.flush()


def read(db, agent=7, sid=9, current=20, mode=None, source=4, event=None, **kw):
    trace = MemoryTrace(sid, current, "The launch?")
    trace.lookup.update(dict(dict(guard_revision=1, memory_mode=mode or
                                  ("agent" if agent else "session")), **kw))
    event = event or lesson(BASE)
    rows = [_Excerpt(event.teaching), _Excerpt("An unrelated value is 08:25.")]
    dialogue = Dialogue(intents=((1, event), (2, lesson(rows[1].content))))
    index = {1: ["stale"], 2: ["safe"]}
    result, d, original = unresolved.project(db, trace, [source, 3], agent, rows, dialogue, index)
    assert result[1] == rows[1] and rows[0].content == event.teaching
    assert dict(d.intents)[1].teaching == result[0].content
    if original:
        assert index == {2:["safe"]} and original.index[1] == ["stale"]
        assert original.history[0] == event.teaching
    return result[0].content, trace.lookup.get("unresolved_fields", [])


def test_scoped_cross_session_and_reordered_projection(db):
    save(db)
    value, log = read(db)
    assert value == BASE.replace("08:25", "▧"*5)
    assert log == [dict(row=1, source=4, edit=6, span=SPAN, status="masked")]
    assert "never project" not in json.dumps(log)


@pytest.mark.parametrize("context", [dict(agent=8), dict(agent=None,sid=5),
                          dict(agent=None,mode="disabled"), dict(current=6),
                          dict(source=9), dict(guard_revision=0)])
def test_no_cross_scope(db, context):
    save(db)
    assert read(db, **context) == (BASE, [])


def test_session_does_not_cross_chats(db):
    save(db, audit("session", None), agent=None)
    assert "08:25" not in read(db, agent=None, sid=5)[0]
    assert read(db, agent=None, sid=6) == (BASE, [])
    assert read(db) == (BASE, [])


@pytest.mark.parametrize("path,value", [
    ("revision.status","active"), ("revision.edit.row",0), ("revision.edit.row","2"),
    ("revision.edit.row",9), ("revision.edit.old",[17,18]), ("revision.edit.old",[-1,2]),
    ("revision.checks.independent",False), ("revision.checks.unique",False),
    ("revision.checks.authorized",False), ("revision.edit.same_field",False),
    ("revision.classified","teach"), ("revision.exclude",False), ("failed",True),
    ("agent_id",9), ("memory_mode","session"), ("edit_revision",1)])
def test_do_not_hide_on_unproven_target(db, path, value):
    record = audit()
    obj = record
    *keys, field = path.split(".")
    for k in keys:
        obj = obj[k]
    obj[field] = value
    save(db, record)
    assert read(db) == (BASE, [])


def test_authorized_prior_only_for_exact_temporal_field(db):
    save(db)
    for ambiguous, i, span in ((False,1,SPAN), (True,1,SPAN), (False,2,SPAN), (False,1,[1,2])):
        value, log = read(db, time_view=dict(ambiguous=ambiguous,
                        historical_fields=[dict(row=i,span=span)]))
        historical = not ambiguous and i==1 and span==SPAN
        assert (value == BASE) == historical
        assert (log[0]["status"]=="historical") == historical


def test_resolved_target_does_not_hide_another_value(db):
    save(db)
    hidden = BASE.replace("08:25","▧"*5)
    assert read(db,event=lesson(hidden)) == (hidden, [])
    assert read(db,source=12,event=lesson(BASE.replace("08:25","12:30")))[1] == []


def test_mask_prior_edit_only_as_whole(db):
    meta = audit()
    meta["revision"]["checks"].update(whole=True)
    save(db,meta)
    e = replace(lesson(BASE),update="correct",replacement="08:25")
    assert read(db,event=e)[0] == ""
    assert read(db,event=replace(e,replacement="Ash")) == (BASE, [])


def test_guard_bound_to_output():
    a = dict(engine=budget.ADAPTIVE, adaptive_revision=5, adaptive_patch="B",guard_revision=1)
    budget.bind(a,"Result","en")
    a["unresolved_fields"] = [dict(row=2)]
    assert not budget.reusable(a,"Result","en")


@pytest.mark.parametrize("mode", ["agent","session"])
@pytest.mark.parametrize("strategy", ["a","b","ab"])
def test_end_to_end_unresolved_never_becomes_evidence(db_env,monkeypatch,mode,strategy):
    monkeypatch.setattr(config,"TEACHING_DRAFT_STAGE","guarded")
    monkeypatch.setattr(config,"TEACHING_EDIT_STAGE","fields")
    change = dict(action="ack",intent=dict(kind="none",update="correct",retired="08:25",
                  replacement="09:10",no_ask=True,no_infer=True))
    interval="from 08:25 to 09:10"
    plan=dict(act="correct",row=1,old="08:25",new=interval,cue="Correct")
    check=approval(value=interval,subject="launch",form="interval")
    query="What is the new launch time?"
    hold=dict(action="hold",intent=dict(kind="recall",request=query,update="none",
              no_ask=True,no_infer=True))
    outputs=[LANG,ACK,dict(observation=True),LANG,change,plan,check,dict(text="I could not update my notes."),
             dict(language=True,faithful=True,same_act=True),LANG,hold]
    calls,msg,records,facts=run_case(outputs,mode,strategy,[BASE,EDIT,query])
    assert records[1][1]["revision"]["status"]=="unresolved"
    assert records[2][1]["unresolved_fields"][0]["status"]=="masked"
    assert all(number not in calls[-1] for number in ("08:25","09:10"))
    assert "Ash" in calls[-1] and "v14.8D" in msg[-1][2]
    assert len(facts)==int(mode=="agent")


@pytest.mark.parametrize("mode", ["agent", "session"])
def test_later_explicit_correction_can_resolve(db_env,monkeypatch,mode):
    monkeypatch.setattr(config,"TEACHING_DRAFT_STAGE","guarded")
    monkeypatch.setattr(config,"TEACHING_EDIT_STAGE","fields")
    change = dict(action="ack",intent=dict(kind="none",update="correct",retired="08:25",
                  replacement="09:10",no_ask=True,no_infer=True))
    interval="from 08:25 to 09:10"
    plan=dict(act="correct",row=1,old="08:25",new=interval,cue="Correct")
    check=approval(value=interval,subject="launch",form="interval")
    later="Correct the launch: replace 08:25 with 09:10 as a single time."
    query="What is the new launch time?"
    hold=dict(action="hold",intent=dict(kind="recall",request=query,update="none",
              no_ask=True,no_infer=True))
    outputs=[LANG,ACK,dict(observation=True),LANG,change,plan,check,
             dict(text="I could not update my notes."),dict(language=True,faithful=True,same_act=True),
             LANG,change,dict(plan,new="09:10"),approval(value="09:10",subject="launch"),
             LANG,hold]
    calls,msg,records,facts=run_case(outputs,mode,"b",[BASE,EDIT,later,query])
    assert records[2][1]["unresolved_fields"]
    assert records[2][1]["revision"]["status"]=="active"
    assert not records[3][1].get("unresolved_fields")
    assert records[3][1]["edit_links"] and "09:10" in calls[-1]


def test_no_duplicate_confirmation_channel(db):
    from backend.teaching_followups import Answer
    save(db)
    trace = MemoryTrace(5, 13, "When?")
    trace.lookup.update(guard_revision=1,memory_mode="agent")
    d = Dialogue(intents=((1, lesson(BASE)),), answers=(Answer(1,BASE,True),))
    rows, current, _ = unresolved.project(db,trace,[4],7,[_Excerpt(BASE)],d,{})
    assert "08:25" not in rows[0].content and not current.answers
    assert d.answers[0].claim == BASE


def test_multiple_disputes_preserve_sibling_and_offsets(db):
    save(db)
    second = audit()
    second["revision"]["edit"]["old"] = [BASE.index("Ash"),BASE.index("Ash")+3]
    save(db,second,mid=8)
    v, logs = read(db)
    assert v == BASE.replace("08:25","▧"*5).replace("Ash","▧"*3)
    assert [x["edit"] for x in logs] == [6,8]


def test_approved_replacement_only_with_projected_link():
    from tests.test_adaptive_145b import Checks, prepare, turn_for
    from tests.test_adaptive_148b import log
    original = "Correct the departure from Red to Blue."
    for linked, whole in ((True,True),(False,True),(True,False)):
        t = turn_for("Correct the departure to Gold.",original)
        t.intent = replace(t.intent,update="correct",retired="from Red to Blue",replacement="Gold")
        t.dialogue = Dialogue(intents=((1,replace(lesson(original),update="correct",
                                                 retired="Red",replacement="Blue")),))
        a=log()
        a.update(binding_revision=1,guard_revision=1)
        start=original.index("Blue")
        if linked:
            a["edit_links"]={"1":dict(value=[start,start+4])}
        plan=dict(act="correct",cue="Correct",row=1,old="from Red to Blue",new="Gold")
        ask=Checks(plan,*([approval(subject="departure",value="Gold",whole=whole)] if linked else []))
        result=prepare(t,ask,a)
        assert (result.status=="active") == (linked and whole)
        if linked:
            assert ask.calls[-1][1]["proposal"]["old"] == "Blue"
        if linked and whole:
            assert t.intent.retired=="Blue" and t.intent.replacement=="Gold"
        assert not ask.items


@pytest.mark.parametrize("scope,old,source",[
    ("Jet","Oak","Jet uses Oak. Kim uses Oak."),
    ("jet","Oak","Jet uses Oak. Kim uses Oak."),
    ("J","Oak","Jet uses Oak. Kim uses Oak."),
    ("Jet","Oak","Jet uses Oak and Oak. Kim uses Oak."),
    ("Jet","Oak","Jet uses Oak. Jet uses Oak."),
    ("Jet","Oak","Jet uses Oakwood. Kim uses Oak."),
    ("Jet","Oak","Jet uses ▧ and Oak. Kim uses Oak."),
    ("Jet","Oak","Jet uses Oak? Kim uses Oak."),
    ("Oak","Oak","Jet uses Oak. Kim uses Oak."),
])
def test_unique_sentence_and_subject_required(scope,old,source):
    from backend.knowledge.revision import scoped_occurrence
    valid = source=="Jet uses Oak. Kim uses Oak." and scope.lower()=="jet"
    assert scoped_occurrence(source,scope,old)==([9,12] if valid else None)


@pytest.mark.parametrize("change",[{},dict(authorized=False),dict(unique=False),
                         dict(independent=False),dict(same_field=False),dict(subject="Kim"),
                         dict(subject=""),dict(subject="Jet uses")])
def test_two_subject_nominations_required(change):
    from tests.test_adaptive_145b import Checks, prepare, turn_for
    from tests.test_adaptive_148b import log
    t=turn_for("Correct Jet from Oak to Elm.","Jet uses Oak. Kim uses Oak.")
    t.intent=replace(t.intent,update="correct",retired="Oak",replacement="Elm",scope="Jet")
    a=log()
    a.update(binding_revision=1,guard_revision=1)
    ask=Checks(dict(act="correct",row=1,old="Oak",new="Elm",cue="Correct"),
               approval(**dict(dict(subject="Jet",value="Elm"),**change)))
    result=prepare(t,ask,a)
    assert not ask.items
    assert (result.status=="active")== (not change)
    if not change:
        assert result.hide==[9,12]
    else:
        assert not result.hide and a["revision"]["edit"]["failure"]=="unbound_occurrence"


def test_pending_repeated_value_only_masks_verified_occurrence(db):
    meta=audit()
    meta["revision"]["edit"].update(scoped_subject=[0,3],old=[9,12])
    save(db,meta)
    assert read(db,event=lesson("Jet uses Oak. Kim uses Oak."))[0]=="Jet uses ▧▧▧. Kim uses Oak."
