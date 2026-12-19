"""V6 deterministic proof tests. No model calls or shared state."""
import json
import pytest

from backend.teaching_actions import TeachingTurn
from backend.teaching_followups import Dialogue
from backend.teaching_intent import Intent
from backend.reply_language import validate_reply_language

ARMS = ("a", "ab", "b")
GATE = dict(family="R2", rule="如果开关打开，则绿灯亮起", facts=["开关打开"])
COURSE = dict(family="R3", subject="数据库原理", category="必修课",
              rule="所有必修课都需要参加期末考试", facts=["数据库原理是必修课"])
JOIN = dict(family="R4", nodes=["小明", "数据库原理", "张老师"],
            rule="若甲选修了乙且乙由丙授课，则丙是甲的任课老师",
            facts=["小明选修了数据库原理", "数据库原理由张老师授课"])
STACK = dict(family="R5", operation="pop", rule="pop 就是拿走最后放进去的那个",
             facts=["我往空栈里先放橙子，再放梨，最后放苹果"])
POP = "那我这会儿 pop 一下，拿出来的是啥呀"
EXAMPLES = [
    (GATE, "那绿灯呢？", "绿灯亮起"),
    (dict(family="R2", rule="If switch A is on and switch B is off, then the lamp glows",
          facts=["Switch A is on", "Switch B is off"]), "Does the lamp glow?", "the lamp glows"),
    (COURSE, "数据库原理要考试不？", "数据库原理需要参加期末考试"),
    (dict(family="R3", subject="StudentID", category="主键", rule="主键不能为 NULL",
          facts=["StudentID 是主键"]), "StudentID 能为 NULL 吗？", "StudentID不能为 NULL"),
    (dict(family="R3", subject="Iris", category="tile", rule="All tiles are green",
          facts=["Iris is a tile"]), "Is Iris green?", "Iris is green"),
    (JOIN, "张老师是小明的任课老师吗？", "张老师是小明的任课老师"),
    (dict(family="R4", nodes=["Iris","Salt","Mark"],
          rule="If X owns Y and Y borders Z, then X contacts Z",
          facts=["Iris owns Salt","Salt borders Mark"]), "Does Iris contact Mark?", "Iris contacts Mark"),
    (STACK, POP, "苹果"),
    ({**STACK, "rule":"pop 就是拿走最先放进去的那个"}, POP, "橙子"),
    (dict(family="R5", operation="dequeue", rule="dequeue removes the first item",
          facts=["The queue is Sun, Moon, Mars"]), "What will dequeue return?", "Sun"),
    (dict(family="R5", operation="FLIP", rule="FLIP 交换首尾元素",
          facts=["列表是A、B、C"]), "FLIP 一下给我看看？", "C、B、A"),
    (dict(family="R5", operation="toggle", rule="toggle 将false变成true，反之亦然",
          facts=["flag是false"]), "执行一次 toggle 后 flag 是啥？", "“true”"),
]


def send(arm, spec, request, *, history=None, action="apply", intent=None, dialogue=Dialogue()):
    metadata = dict(kind="relation", evidence="rule", request=request, update="none",
                    no_ask=False, no_infer=False)
    metadata.update(intent or {})
    if history is None:
        history = (spec["rule"], *spec["facts"])
    lang = "zh" if any("一" <= c <= "鿿" for c in request) else "en"
    turn = TeachingTurn(arm, lang, request, history, dialogue=dialogue, require_intent=True)
    reply = turn.render(json.dumps(dict(action=action, intent=metadata, **spec)))
    validate_reply_language(reply, target=lang, current_text=request, evidence_texts=history)
    return turn, reply


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("spec,q,result", EXAMPLES)
def test_results_are_derived_from_teacher_evidence(arm, spec, q, result):
    t, reply = send(arm, {**spec, "text":"Model guess"}, q)
    if arm == "b":
        assert reply == t.hold
    else:
        assert reply.startswith("[inferred] "+result)
        assert all(x in reply for x in [spec["rule"], *spec["facts"]])
        assert "Model guess" not in reply


@pytest.mark.parametrize("spec,q,result", EXAMPLES)
@pytest.mark.parametrize("arm", ("a","ab"))
def test_no_missing_sources_or_silent_continuation(arm, spec, q, result):
    for history in [(spec["rule"],), tuple(spec["facts"]), ()]:
        t, reply = send(arm, spec, q, history=history)
        assert reply == t.hold
    for override in [dict(no_infer=True), dict(evidence="direct"), dict(kind="recall")]:
        t, reply = send(arm, spec, q, intent=override)
        assert reply == t.hold
    t, reply = send(arm, spec, spec["facts"][-1], intent=dict(kind="none",request="",update="teach"))
    assert reply == t.ack


@pytest.mark.parametrize("arm", ARMS)
def test_no_unmarked_selection_from_ordered_state(arm):
    history = ("数据结构这章刚学栈，咱这题的 "+STACK["rule"]+"。", STACK["facts"][0]+"。")
    for candidate in ("橙子","梨","苹果"):
        t, reply = send(arm, dict(text=candidate,sources=list(history)), POP, history=history,
                        action="report", intent=dict(kind="recall"))
        assert reply == t.hold
    t, reply = send(arm, STACK, POP, history=history)
    assert reply == t.hold if arm=="b" else reply.startswith("[inferred] 苹果")


@pytest.mark.parametrize("spec,q", [
    ({**GATE,"facts":["绿灯亮起"]}, "开关打开了吗？"),
    ({**GATE,"rule":"如果开关打开且电源正常，则绿灯亮起"}, "绿灯亮了吗？"),
    ({**COURSE,"rule":"大部分必修课都需要参加期末考试"}, "数据库原理要考试吗？"),
    ({**COURSE,"facts":["数据库原理不是必修课"]}, "数据库原理要考试吗？"),
    ({**JOIN,"facts":[JOIN["facts"][0],"其他课程由张老师授课"]}, "张老师是小明的任课老师吗？"),
    (STACK,"执行两次 pop 结果是什么？"),
    (STACK,"先 push 再 pop 呢？"),
    (STACK,"那另一个操作呢？"),
    ({**STACK,"rule":"pop 表示自己选择一个元素"},POP),
    (dict(family="R6", rule="面积等于长乘以宽",facts=["长是3","宽是4"]), "面积是多少？"),
    ({**GATE,"rule":"若开关打开，则绿灯亮起且蓝灯熄灭"}, "绿灯亮起吗？"),
    ({**GATE,"rule":"若开关打开，则结果是3+4"}, "结果是几？"),
])
def test_no_extensions_beyond_allowed_families(spec,q):
    t, reply = send("ab",spec,q)
    assert reply == t.hold


@pytest.mark.parametrize("arm", ("a","ab"))
def test_question_and_withdrawal_cannot_supply_premise(arm):
    for fact in ("开关打开？", "如果开关打开，记录温度。", "不是开关打开", "也许开关打开"):
        t, reply = send(arm, GATE, "绿灯亮起吗？",history=(GATE["rule"],fact))
        assert reply == t.hold
    for s in ["撤销开关打开。", "开关打开这条先划掉。", "开关没有打开。"]:
        t, reply = send(arm, GATE, "绿灯亮起吗？",history=(GATE["rule"],"开关打开",s))
        assert reply == t.hold


@pytest.mark.parametrize("arm", ("a","ab"))
def test_proposals_cannot_hide_a_known_fact_or_claim_other_answers(arm):
    for spec,q in [(COURSE,"数据库原理要考试吗？"),(STACK,POP),(JOIN,"张老师是小明的任课老师吗？")]:
        proposal=dict(spec, ask=True, facts=spec["facts"][:-1])
        t, reply=send(arm,proposal,q,history=(spec["rule"],*spec["facts"]))
        assert not reply.endswith("？")
        assert not t.question


@pytest.mark.parametrize("arm", ("a","ab"))
def test_one_gap_is_specific_and_not_the_answer(arm):
    spec=dict(COURSE, ask=True,facts=[])
    q="数据库原理要考试吗？"
    t,reply=send(arm,spec,q)
    if arm=="ab":
        assert t.question and reply=="数据库原理属于哪一类？"
        _,repeat=send(arm,spec,q,dialogue=Dialogue(asked=(t.question,)))
        assert "？" not in repeat
    else:
        assert "？" not in reply and not t.question
    _,forbidden=send(arm,spec,q,intent=dict(no_ask=True))
    assert "？" not in forbidden


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("side,expected", [("最先","橙子"),("最后","苹果")])
def test_complete_quoted_operation_with_scope_prefix(arm,side,expected):
    rule="咱这题的 pop 就是拿走"+side+"放进去的那个。"
    history=("数据结构这章刚学栈，"+rule+STACK["facts"][0]+"。",)
    t,reply=send(arm,dict(STACK,rule=rule),POP,history=history)
    if arm=="b":
        assert reply==t.hold
    else:
        assert reply.startswith("[inferred] "+expected) and rule[:-1] in reply


@pytest.mark.parametrize("arm", ("a","ab"))
def test_natural_role_binding_matches_both_relations(arm):
    spec=dict(JOIN,rule="一个学生选修了某门课，那么这门课的授课老师就是他的任课老师")
    q="张老师是不是小明的任课老师？"
    _,reply=send(arm,spec,q)
    assert reply.startswith("[inferred] 张老师是小明的任课老师")
    bad=dict(spec,facts=[spec["facts"][0],"心理学由张老师授课"])
    t,reply=send(arm,bad,q)
    assert reply==t.hold


@pytest.mark.parametrize("arm", ARMS)
def test_explicit_result_is_still_a_direct_report(arm):
    actual="数据库原理需要参加期末考试"
    history=(COURSE["rule"],COURSE["facts"][0],actual)
    _,reply=send(arm,dict(text=actual,sources=[actual]),"数据库原理要考试吗？",
                 action="report",history=history)
    assert reply==actual


@pytest.mark.parametrize("arm", ("a","ab"))
def test_no_rule_choice_or_arbitrary_state_selection(arm):
    for extra in ["pop 就是拿走最先放进去的那个。", "列表是李子、草莓、梨。"]:
        t,reply=send(arm,STACK,POP,history=(STACK["rule"],STACK["facts"][0],extra))
        assert reply==t.hold
    t,reply=send(arm,GATE,"绿灯亮起吗？",history=(GATE["rule"],"开关打开","如果开关打开，则绿灯熄灭"))
    assert reply==t.hold


@pytest.mark.parametrize("arm", ("a","ab"))
def test_retired_premises_do_not_support_a_proof(arm):
    old=COURSE["facts"][0]
    change="更正，数据库原理是选修课。"
    intent=Intent("none","","correct",change,False,False,retired=old,replacement="数据库原理是选修课")
    t,reply=send(arm,COURSE,"数据库原理要考试吗？",
                 history=(COURSE["rule"],old,change),dialogue=Dialogue(intents=((3,intent),)))
    assert reply==t.hold


@pytest.mark.parametrize("arm", ARMS)
def test_conditional_cannot_be_reported_as_unconditional(arm):
    t,reply=send(arm,dict(value="绿灯亮起",sources=[GATE["rule"]]),"绿灯亮了吗？",
                 action="report",intent=dict(kind="recall"),history=(GATE["rule"],))
    assert reply==t.hold
