"""Fixed component and service contracts, no external clients or production DB."""
import asyncio
import json

import pytest

from backend import teaching_rules as rules
from backend.knowledge import proof
from backend.teaching_intent import Intent
from tests.test_adaptive_145 import fixture
from tests.test_adaptive_146 import audit, CHECK, VERDICT, FRAME, ask_case
from tests.test_validation_trace import db_env, run_case, LANG, ACK, events


@pytest.mark.parametrize('text', [
    '只使用一次规则', '执行1次操作', '仅应用 １ 次', '推导1遍', 'Apply once',
    'Use the rule 1 time', '只做一步', '执行一次，给出第11项的名称', '请判断门是否开启？'])
def test_one(text):
    assert rules.application_limit(text).allowed


@pytest.mark.parametrize('text', [
    '用11次规则', '应用2次', '连续执行一次', '先做一次再做一次', '重复三遍',
    'Apply twice', 'Use the rule 11 times', 'Apply once and then apply again',
    '3 steps', 'apply once and apply once', '请推两步', '请执行0次', '计算 1+2', '推导1.1次'])
def test_many(text):
    assert not rules.application_limit(text).allowed


def test_only_exclude_verified_lesson():
    lesson = '每次需要连续启动两次。'
    assert rules.application_limit(lesson+'执行一次。', lesson).allowed
    assert not rules.application_limit(lesson+'执行一次。').allowed
    assert not rules.application_limit(lesson+'执行两次。', lesson).allowed
    assert not rules.application_limit(lesson+lesson, lesson).allowed


@pytest.mark.parametrize('ending', ['.', '。', '！'])
def test_local_uses_original_fact(ending):
    frame = proof.LocalFrame(family='R2', rule='If the label is grey, the gate locks.',
        facts=['On site, the label is grey'+ending], nodes=[],
        parts=['the label is grey','the gate locks'], premises=['the label is grey'+ending])
    assert proof.local_bind(frame, rules.clean(frame.rule), frame.facts, 'Does the gate lock?') == 'the gate locks'


def fresh(frame, question='Is Pass Uno valid?', policy='a'):
    t=fixture(question, frame['rule'], *frame['facts'], strategy=policy)
    t.unified_proof=True
    t.intent=Intent('relation', question, 'none','',False,False,evidence='rule')
    t.proof_family=frame['family']
    return t


def recover(t, *answers):
    log=dict(audit(),proof_revision=1)
    items=list(answers)
    async def fixed(messages):
        value=items.pop(0)
        return value if isinstance(value,str) else json.dumps(value)
    ans=asyncio.run(proof.recover(t,fixed,log))
    assert not items
    return ans,log


@pytest.mark.parametrize('value,status', [
    ({},'empty_frame'), ('{','unparsed'), ({'family':'R2'},'unparsed'),
    ({'no_proof':'missing_premise'},'no_proof'), ({'no_proof':'anything'},'unparsed'),
    ({'no_proof':'scope','facts':[]},'unparsed'), (dict(FRAME,family='R3'),'family_mismatch')])
def test_distinct_proof_failures(value,status):
    t=fresh(FRAME)
    ans,log=recover(t,value)
    assert ans==t.hold and log['proof'].get('binding_failure',log['proof']['status'])==status and not t.question


RULE = "If the lock of a case is brass and that case is not empty, then that case is tagged."
FACTS = ["The lock of Case Iva is brass.", "Case Iva is not empty."]
Q = "Is Case Iva tagged?"
PARTS = ["the lock of a case is brass", "that case is not empty", "that case is tagged"]
LINKED = dict(family="R2",rule=RULE,facts=FACTS,parts=PARTS,nodes=[],entity="Case Iva",
              rule_subjects=["the lock of a case","that case","that case"],
              fact_subjects=["The lock of Case Iva","Case Iva"],
              rule_variables=["a case","that case","that case"],
              fact_variables=["Case Iva","Case Iva"],premises=FACTS)
OWNED = dict(CHECK,relations_preserved=True)


def test_anchored_possession():
    t=fresh(LINKED,Q)
    ans,log=recover(t,LINKED,OWNED,VERDICT)
    assert ans.startswith("[inferred] Case Iva is tagged")
    assert log["proof"]["variable_spans"]["facts"][0]==[12,20]


@pytest.mark.parametrize('subject', ['The lid of Case Iva','The lock of Case Ival',
                                     'The lock of Case Kit','The old lock of Case Iva'])
def test_wrong_part_or_owner(subject):
    facts=[subject+' is brass.',FACTS[1]]
    frame=dict(LINKED,facts=facts,premises=facts,fact_subjects=[subject,'Case Iva'])
    t=fresh(frame,Q)
    ans,log=recover(t,frame)
    assert ans==t.hold and log["proof"]["status"]=="binding"


@pytest.mark.parametrize("bad",list(OWNED))
def test_ownership_veto(bad):
    t=fresh(LINKED,Q)
    ans,log=recover(t,LINKED,dict(OWNED,**{bad:False}))
    assert ans==t.hold and log["proof"]["binding_failure"]=="subject_veto"


def test_subject_pronoun_compatibility():
    t=fresh(FRAME)
    assert recover(t,FRAME,CHECK,VERDICT)[0].startswith("[inferred]")


@pytest.mark.parametrize("updates",[
    dict(rule_variables=[]),dict(fact_variables=[]),dict(fact_variables=['Case','Case Iva']),
    dict(fact_variables=['Case Iva','Case Iva','Case Iva']),
    dict(rule_variables=['the lock of a case','that case','that case']),
    dict(facts=[FACTS[0],'Case Iva is empty.'],premises=[FACTS[0],'Case Iva is empty.']),
])
def test_deny_missing_or_modified_relation(updates):
    frame=dict(LINKED,**updates)
    t=fresh(frame,Q)
    assert recover(t,frame)[0]==t.hold


def confirm(t, value, log, *answers):
    items=list(answers)
    async def fixed(messages):
        assert 'actual request' in messages[0]['content']
        return json.dumps(items.pop(0))
    ans=asyncio.run(proof.confirm(t,value,fixed,log))
    assert not items
    return ans


def test_recovery_not_reviewed_twice():
    t=fresh(LINKED,Q)
    ans,log=recover(t,LINKED,OWNED,VERDICT)
    assert confirm(t,ans,log)==ans
    assert log['confirmation']['route']=='reviewed'
    t.conclusion=('other',t.conclusion[1])
    assert confirm(t,ans,log)==t.hold and not t.conclusion


def test_no_second_route_after_veto():
    t=fresh(LINKED,Q)
    ans,log=recover(t,LINKED,OWNED,dict(VERDICT,complete=False))
    assert confirm(t,ans,log)==t.hold and log['proof']['status']=='rejected'


BASE='If the lid is open, then the lamp is blue.'
PRE='The lid is open.'
GOAL='Is the lamp blue?'


def native(question=GOAL,arm='a'):
    t=fixture(question,BASE,PRE,strategy=arm)
    t.unified_proof=True
    data=dict(action='apply',family='R2',rule=BASE,facts=[PRE],
            intent=dict(kind='relation',request=question,update='none',no_infer=False,
                        no_ask=False,evidence='rule',binary=True))
    ans,log,calls=ask_case(t,data,log=dict(audit(),proof_revision=1))
    assert not calls
    return t,ans,log,data


@pytest.mark.parametrize("verdict",[
    dict(VERDICT,relevant=False,failure='unrelated'), dict(VERDICT,authorized=False),
    dict(VERDICT,entails=False), dict(VERDICT,complete=False),
    dict(VERDICT,failure='scope'), {},dict(VERDICT,extra=True)])
def test_wrong_attribute_not_released(verdict):
    t,ans,log,_=native('Is the lamp damaged?')
    assert t.conclusion and ans.startswith('[inferred]')
    assert confirm(t,ans,log,verdict)==t.hold and not t.conclusion
    assert log['confirmation']['status'] in ('verdict_schema','rejected')


def test_does_not_override_b():
    t,ans,log,_=native(arm='b')
    assert confirm(t,ans,log)==t.hold and not t.conclusion


def test_accepted_native_must_stay_current():
    t,ans,log,_=native()
    assert confirm(t,ans,log,VERDICT)==ans
    assert proof.after_write(t,ans,log)==ans
    log['projected_ids']=[99]
    assert proof.after_write(t,ans,log)==t.hold and not t.conclusion


@pytest.mark.parametrize('mode', ['agent','session'])
@pytest.mark.parametrize('arm', ['a','ab'])
@pytest.mark.parametrize('accept', [True,False])
def test_final_gate_in_service(db_env,mode,arm,accept):
    data=native()[3]
    outputs=[LANG,ACK,dict(observation=True),LANG,data,dict(VERDICT,relevant=accept)]
    if accept:
        outputs += [dict(text="The lamp is blue."),dict(language=True,faithful=True,same_act=True)]
    calls,messages,records,facts=run_case(outputs,mode,arm,[BASE+" "+PRE,GOAL])
    last=records[-1][1]
    assert messages[-1][1].startswith('[inferred]') is accept
    assert (last['confirmation']['status']=='accepted') is accept
    assert len(facts)==int(mode=='agent')
    assert len(calls)==(8 if accept else 6)
    assert events(db_env)[-1]['synthetic']['validation']['confirmation']['route']=='native_review'


@pytest.mark.parametrize('phrase,ok', [('一次',True),('1次',True),('十一次',False),('2次',False)])
def test_same_limit_in_live_path(db_env,phrase,ok):
    q=f'应用{phrase}规则，请判断一下，灯亮吗？'
    data=dict(action='apply',family='R2',rule='若电池接通，则灯亮。',facts=['电池接通。'],
              intent=dict(kind='relation',request=q,evidence='rule',update='none',
                          no_ask=True,no_infer=False))
    lang=dict(LANG,language='zh')
    outputs=[lang,ACK,dict(observation=True),lang,data]
    if ok:
        outputs += [VERDICT,dict(text='灯亮。'),dict(language=True,faithful=True,same_act=True)]
    _,msgs,records,_=run_case(outputs,'session','a',[data['rule']+data['facts'][0],q])
    assert msgs[-1][1].startswith('[inferred]') is ok
    assert records[-1][1]['confirmation']['count']==('once' if ok else 'invalid_count')
    if not ok:
        assert records[-1][1]['guard']['reason']=='operation_limit'


def test_class_modifier_requires_review():
    q='Is Eni eligible?'
    rule='All badges with ribbons are eligible.'
    fact='Eni is a badge.'
    t=fixture(q,rule,fact,strategy='a')
    t.unified_proof=True
    data=dict(action='apply',family='R3',subject='Eni',category='badge',rule=rule,facts=[fact],
              intent=dict(kind='relation',request=q,update='none',no_infer=False,
                          no_ask=False,evidence='rule',binary=True))
    ans,log,_=ask_case(t,data,log=dict(audit(),proof_revision=1))
    assert t.conclusion
    assert confirm(t,ans,log,dict(VERDICT,entails=False,failure='scope'))==t.hold


def test_empty_frame_not_no_proof():
    t=fresh(FRAME)
    assert recover(t,'{"no_proof":"other","no_proof":"scope"}')[1]['proof']['status']=='unparsed'
