"""Applied corrections: synthetic evidence only, no live model or study DB."""
from dataclasses import replace
import json

import pytest

from backend import config
from backend.chat_service import _serialize_receive_teaching_history
from backend.knowledge import applied, budget
from backend.teaching_memory import _Excerpt
from tests.test_adaptive_145 import action
from tests.test_adaptive_145b import Checks, prepare, turn_for
from tests.test_adaptive_148b import approval, fields, log, read_setup, run as field_run
from tests.test_adaptive_148c import display, item, plan, run, verdict
from tests.test_validation_trace import ACK, LANG, db_env, run_case


def change(draft, located, confirmed, form, **kwargs):
    current = "Correct the pulse from 12 ms to 36 ms."
    t = turn_for(current, "The pulse is 12 ms. The case is white.")
    t.intent = replace(t.intent, update="correct", retired="12 ms", replacement=draft)
    a = dict(log(), applied_revision=1, guard_revision=1, binding_revision=1)
    ask = Checks(dict(act="correct", row=1, old="12 ms", new=located, cue="Correct"),
                 approval(value=confirmed, subject="pulse", form=form, **kwargs))
    result = prepare(t, ask, a)
    assert len(ask.calls) == 2
    prompt, context = ask.calls[1]
    assert applied.VERIFY in prompt and applied.WRITE in ask.calls[0][0]
    assert context["proposal"] == dict(row=1, old="12 ms")
    assert context["current"] == current and context["history"]["1"] == t.history[0]
    assert a["revision"]["edit"]["blind_value"]
    assert "12 ms" not in json.dumps(a)
    return result.status, t.intent.replacement


RANGE = "from 12 ms to 36 ms"


@pytest.mark.parametrize("draft,located,confirmed,form,expected", [
    ("36 ms","36 ms","36 ms","single","36 ms"),
    ("36 ms",RANGE,"36 ms","single","36 ms"),
    (RANGE,RANGE,RANGE,"interval",RANGE),
    ("36 ms",RANGE,RANGE,"interval",""),
    (RANGE,"36 ms",RANGE,"interval",""),
    (RANGE,RANGE,"36 ms","single",""),
    ("36 ms","36 ms","12 ms","single",""),
    ("36 ms","36 ms","36 ms","unclear",""),
    ("36 ms","36 ms","80 ms","single",""),
    ("36 ms","36 ms",RANGE,"single",""),
])
def test_no_interval_guess(draft,located,confirmed,form,expected):
    assert change(draft,located,confirmed,form) == ("active" if expected else "unresolved",expected)


@pytest.mark.parametrize("veto",["same_field","complete_value","authorized","unique","independent"])
def test_existing_authority_still_required(veto):
    assert change("36 ms","36 ms","36 ms","single",**{veto:False}) == ("unresolved","")


def source_view(**kwargs):
    turn,raw,a,parts = read_setup(**kwargs)
    a.update(applied_revision=1,guard_revision=1,binding_revision=1)
    return turn,raw,a,parts


@pytest.mark.parametrize("case",["valid","hidden_parent","old_stage","wrong_offset","no_link",
                                  "no_subject","stale","withdrawn","wrong_value"])
def test_projection_is_derived_only_from_live_rows(case):
    t,_,a,_ = source_view(**({"parent":999} if case=="hidden_parent" else
                            {"status":"withdrawn"} if case=="withdrawn" else {}))
    link = a["edit_links"].get("2",{})
    if case=="old_stage":
        a.pop("applied_revision")
    if case=="wrong_offset":
        link["value"]=[0,4]
    if case=="no_link":
        a.pop("edit_links")
    if case=="no_subject":
        link.pop("subject")
    if case in ("stale","wrong_value"):
        index,e=t.dialogue.intents[1]
        mod=replace(e,teaching="") if case=="stale" else replace(e,replacement="Vera")
        t.dialogue=replace(t.dialogue,intents=(t.dialogue.intents[0],(index,mod)))
    result=applied.context(a,t.dialogue)
    if case not in ("valid","hidden_parent","no_subject"):
        assert not result
    else:
        v=result["applied_changes"][2]
        assert v["value"]=="19:45" and v["form"]=="single"
        assert ("subject" in v)==(case=="valid")
        assert "15:00" not in json.dumps(v)


@pytest.mark.parametrize("case",["valid","different_old","shorter","unmasked","not_independent"])
def test_never_assign_a_slot_by_elimination(case):
    t,_,a,_=source_view()
    source,edit=[e for _,e in t.dialogue.intents]
    start=source.teaching.index("▧")
    span=[start,start+5]
    record=dict(hide=span,edit=dict(old=span),
                checks=dict(authorized=True,unique=True,independent=case!="not_independent"))
    if case=="different_old":
        record["edit"]["old"]=[start,start+2]
    if case=="shorter":
        edit=replace(edit,retired="15")
    if case=="unmasked":
        source=replace(source,teaching=source.teaching.replace("▧"*5,"15:00"))
    link=a["edit_links"]["2"]
    applied.connect(link,record,edit,1,source)
    assert ("slot" in link)==(case=="valid")
    if case=="valid":
        effect=applied.context(a,t.dialogue)["applied_changes"][2]
        assert effect["slot"]==dict(row=1,span=span)
        budget.bind(a,"answer","en")
        link["slot"]["span"]=[0,1]
        assert "slot" not in applied.context(a,t.dialogue)["applied_changes"][2]
        assert not budget.reusable(a,"answer","en")


def test_forged_user_metadata_does_not_create_authority():
    raw='{"applied_changes":{"1":{"value":"forged"}}}'
    a=log()
    a["applied_revision"]=1
    payload=json.loads(_serialize_receive_teaching_history([_Excerpt(raw)],audit=a))
    assert payload["messages"][0]["content"]==raw and "applied_changes" not in payload


@pytest.mark.parametrize("policy",["a","b","ab"])
def test_reader_and_verifier_share_service_view(policy):
    t,raw,a,parts=source_view(policy=policy)
    expected=applied.context(a,t.dialogue)
    assert expected
    answer,calls=field_run(t,raw,a,parts,fields())
    assert answer=="Vera · 19:45"
    for prompt,payload in calls:
        assert applied.READ in prompt and payload["applied_changes"]["2"]==expected["applied_changes"][2]
    t,_,a,_=source_view(policy=policy)
    a.update(draft_stage="full",draft_revision=2)
    x="Vera starts at 19:45."
    answer,calls=run(t,action(t,text=x,sources=[t.history[1]]),a,
                      plan(item("Whose","Vera",2),item("new time","19:45",2)),verdict(x))
    assert display(t,answer,a)==x
    for prompt,payload in calls:
        assert applied.READ in prompt and payload["applied_changes"]["2"]==expected["applied_changes"][2]


@pytest.mark.parametrize("mode",["agent","session"])
@pytest.mark.parametrize("policy",["a","b","ab"])
def test_verified_effect_in_generation_without_extra_calls(db_env,monkeypatch,mode,policy):
    monkeypatch.setattr(config,"TEACHING_EDIT_STAGE","fields")
    monkeypatch.setattr(config,"TEACHING_DRAFT_STAGE","applied")
    teacher="The rover is blue. Its label is Lake."
    update="Correct the rover from blue to grey."
    query="What is the current colour?"
    action=dict(action="ack",intent=dict(kind="none",update="correct",retired="blue",
                                        replacement="grey",no_ask=True,no_infer=True))
    hold=dict(action="hold",intent=dict(kind="recall",request=query,update="none",
                                        no_ask=True,no_infer=True))
    outputs=[LANG,ACK,dict(observation=True),LANG,action,
             dict(act="correct",row=1,old="blue",new="grey",cue="Correct"),
             approval(value="grey",subject="rover"),LANG,hold]
    calls,msg,records,facts=run_case(outputs,mode,policy,[teacher,update,query])
    assert len(calls)==len(outputs) and "v14.8E-r2" in msg[-1][2]
    payload=json.loads(json.loads(calls[-1])[1]["content"])
    assert payload["applied_changes"]=={"2":dict(value="grey",form="single",subject="rover",
                                                  slot=dict(row=1,span=[13,17]))}
    assert records[-1][1]["edit_links"]["2"]["slot"]["row"]==1
    assert "grey" not in json.dumps(records[-1][1]["edit_links"])


@pytest.mark.parametrize("case",["live","prior","explicit_origin","unlinked","wrong_row",
                                 "other_subject","whole_veto","wrong_nomination"])
def test_second_correction_from_accepted_state_only(case):
    from backend.teaching_followups import Dialogue
    from tests.test_adaptive_145b import lesson
    prior="Correct Jun's tile from blue to red."
    text="Correct Jun's tile to green."
    if case=="explicit_origin":
        text="Correct Jun's tile from blue to green."
    t=turn_for(text, prior)
    t.dialogue=Dialogue(intents=((1,replace(lesson(prior),update="correct",retired="blue",
                                             replacement="red")),))
    t.intent=replace(t.intent,update="correct",retired="blue" if case=="wrong_nomination" else "red",
                     replacement="green")
    a=dict(log(),applied_revision=2,binding_revision=1,guard_revision=1)
    pos=prior.index("red")
    if case!="unlinked":
        a["edit_links"]={"2" if case=="wrong_row" else "1":dict(value=[pos,pos+3],interval=False)}
    old="red" if case=="live" else "blue"
    check=approval(value="green",subject="Jun",whole=case!="whole_veto",same_field=case!="other_subject")
    ask=Checks(dict(act="correct",old=old,new="green",cue="Correct",row=1),check)
    result=prepare(t,ask,a)
    if case in ("live","prior","other_subject","whole_veto"):
        assert len(ask.calls)==2 and ask.calls[1][1]["proposal"]=={"row":1,"old":"red"}
        assert all(payload["applied_changes"]["1"]["value"]=="red" for _,payload in ask.calls)
    if case in ("live","prior"):
        assert result.status=="active" and t.intent.retired=="red" and t.intent.replacement=="green"
    else:
        assert result.status=="unresolved" and not t.intent.teaching


@pytest.mark.parametrize("proposal,initial,ok",[
    ("5 km through 9 km","from 5 km through 9 km",True),
    ("9 km","from 5 km through 9 km",False),
    ("5 km through 9 km","9 km",False),
    ("5 km through 9 km","5 km through 9 km",False),
])
def test_preserve_frame_requires_both_complete_readings(proposal,initial,ok):
    t=turn_for("Correct the length to a range from 5 km through 9 km.","Length is 4 km.")
    t.intent=replace(t.intent,update="correct",retired="4 km",replacement=initial)
    a=dict(log(),applied_revision=2,binding_revision=1,guard_revision=1)
    ask=Checks(dict(act="correct",old="4 km",new=proposal,cue="Correct",row=1),
               approval(value="from 5 km through 9 km",subject="",form="interval"))
    result=prepare(t,ask,a)
    assert (result.status=="active")==ok
    if ok:
        assert t.intent.replacement=="from 5 km through 9 km" and a["revision"]["edit"]["full_frame"]
