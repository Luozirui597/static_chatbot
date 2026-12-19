"""Regression coverage for ordinary API teaching. No service or database secrets."""
import json

import pytest

from backend.reply_language import ReplyLanguageMismatchError, validate_reply_language
from backend.teaching_actions import TeachingTurn


RULE = "In this network, if X links to Y and Y links to Z, then X links to Z."
FIRST = "Alder links to Birch."
SECOND = "Birch links to Pine."
QUERY = "Does Alder link to Pine? You may ask one question."
CHAIN = dict(nodes=["Alder", "Birch", "Pine"], relation="links to", rule=RULE)
FULL = (RULE, FIRST, SECOND)


def render(arm="ab", current=QUERY, history=FULL, action="infer", previous=(), **fields):
    turn = TeachingTurn(arm, "en", current, history, previous)
    return turn.render(json.dumps({**CHAIN, "action": action, **fields}))


@pytest.mark.parametrize("word", ["Dublin.", "RAV36", "Paris", "RIN73.", "12345", "**RAV36**"])
def test_single_source_value_survives_label_stripping(word):
    validate_reply_language(word, target="en", current_text="Repeat the name or code.",
                            evidence_texts=("Dublin. Paris. The code is RAV36. RIN73. 12345.",))


@pytest.mark.parametrize("answer,query,context", [
    ("RAV36", "Explain this code.", "The code is RAV36."),
    ("Paris.", "Why did you say that?", "Paris."),
    ("Bonjour", "What is the capital?", "Bonjour."),
    ("[inferred]", "Which label?", "The label is RAV36."),
    ("请告诉我", "What is the code?", "The code is RAV36."),
    (r"\(0.6 \times 0.35 = 0.21\)", "What is their joint probability?", "They are independent."),
])
def test_short_reply_does_not_disable_language_check(answer, query, context):
    with pytest.raises(ReplyLanguageMismatchError):
        validate_reply_language(answer, target="en", current_text=query, evidence_texts=(context,))


@pytest.mark.parametrize("arm", ["a", "ab"])
def test_matched_sequence(arm):
    gap = render(arm, history=(RULE, FIRST), action="gap", missing="second", ask=True)
    assert "Birch" in gap and "Pine" in gap and "Alder" not in gap
    assert gap.endswith("?") == (arm == "ab")
    # Even if the provider reopens an old question on a supplement, stop.
    assert render(arm, SECOND, (RULE, FIRST, QUERY)) == "Understood."
    final = render(arm)
    assert final.startswith("[inferred] Alder links to Pine.")
    assert all(t in final for t in [RULE, FIRST[:-1], SECOND[:-1]])
    assert "confirm" in render(arm, history=(*FULL, "I withdraw the statement that Birch links to Pine."))


@pytest.mark.parametrize("text", [
    "Could you give me the missing link?", "Tell me the missing premise.",
    "I would need you to tell me the answer.", "Please provide more information.",
    "请补充一个条件。", "我需要你告诉我答案。",
])
def test_requests_cannot_be_disguised_as_reports(text):
    assert "confirm" in render("a", action="report", sources=[FIRST], text=text)


def test_clarification_not_knowledge_request():
    assert render("a", action="clarify") == "Which item do you mean?"


def test_ab_one_neutral_question_and_no_shortcut():
    args = dict(action="gap", missing="second", ask=True, history=(RULE, FIRST))
    q = render(**args)
    assert q == "What relationship, if any, is there between Birch and Pine?"
    assert "?" not in render(previous=(q,), **args)
    assert "?" not in render(current=QUERY+" Do not ask me any questions.", **args)
    assert "?" not in render(**{**args, "ask": False})
    for extra in ["I will not give any further information about that link.",
                  "I revoke the rule.", "Birch links to Elm. Elm links to Pine."]:
        assert "?" not in render(**{**args, "history": (RULE, FIRST, extra)})
    assert "?" not in render(action="gap", missing="second", ask=True, history=(RULE,))
    assert "?" not in render(action="gap", missing="second", ask=True, history=(FIRST,))
    assert "?" not in render(action="gap", missing="second", ask=True)
    assert "?" not in render(action="gap", missing="target", ask=True)


def test_rule_question_does_not_supply_rule():
    q = render(action="gap", rule="", missing="rule", history=(FIRST, SECOND), ask=True)
    assert q.endswith("?") and "then" not in q and "Alder" not in q


@pytest.mark.parametrize("rule", [
    "I call it R1. Area is length times width.",
    "If X links to Y and Y links to Z, then Z links to X.",
    "If X links to Y and Y knows Z, then X links to Z.",
    "If X links to Y and Z links to Y, then X links to Z.",
    "A mapping and a three-coloring imply colorability.",
    "An operator with distinct real eigenvalues is diagonalizable.",
])
def test_r1_requires_actual_transitive_rule(rule):
    assert "confirm" in render(rule=rule, history=(rule, FIRST, SECOND))


def test_unsupported_and_partial_chains():
    assert "confirm" in render(history=(FIRST, SECOND))
    assert "confirm" in render(history=(RULE, FIRST, "Does Birch link to Pine?"))
    assert "confirm" in render(history=(RULE, FIRST, "It is not true that Birch links to Pine."))
    assert "confirm" in render(history=(RULE, FIRST, "Pine links to Birch."))
    assert "confirm" in render(current="Does Alder link to Maple?")
    assert "confirm" in render(current=QUERY+" Do not infer.")
    assert render(history=(*FULL, "Alder links to Pine.")) == "Alder links to Pine"


def test_gate_and_exception_require_current_evidence():
    rule = "Only while the latch is green, if X links to Y and Y links to Z then X links to Z."
    blocker = "A red flag blocks this rule."
    ready = "The latch is now green."
    clear = "There is no red flag."
    h = (rule, FIRST, SECOND, blocker, clear)
    assert "confirm" in render(rule=rule, history=h, conditions=[clear])
    assert "confirm" in render(rule=rule, history=h+("The latch is not green.",), conditions=[clear])
    assert "confirm" in render(rule=RULE, history=h, conditions=[])
    facts = [ready, clear]
    assert "[inferred]" in render(rule=rule, history=h+(ready,), conditions=facts)
    assert "confirm" in render(rule=rule, history=h+(ready, "A red flag is present."), conditions=facts)
    assert "confirm" in render(rule=rule, history=h+(ready, "The latch is not green."), conditions=facts)


def test_zh_and_invalid_actions():
    rule = "若X联络Y且Y联络Z，则X联络Z。"
    turn = TeachingTurn("ab", "zh", "松塔是否联络灯标？", (rule, "松塔联络石桥。", "石桥联络灯标。"))
    assert "[inferred] 松塔联络灯标" in turn.render(json.dumps(dict(
        action="infer", nodes=["松塔", "石桥", "灯标"], rule=rule, relation="联络")))
    for invalid in ("{", "[]", "Please ask me.", '{"action":"infer","nodes":[1,2,3]}'):
        assert turn.render(invalid) == turn.hold



def test_scope_and_direction_cannot_be_replaced_by_proposal():
    assert "confirm" in render(current="Does Pine link to Alder?")
    assert "confirm" in render(current="Alder links to Pine. Understood?")
    assert "confirm" in render(current=QUERY, history=(FIRST, SECOND, "Suppose " + RULE))
    assert RULE in render(rule="If X links to Y and Y links to Z, then X links to Z")


def test_school_benchmark_and_unrelated_prior_withdrawal():
    rule = "On the difficult exam, if X ranks above Y and Y above Z by pass rate, then X ranks above Z."
    h = ("I withdraw the claim that Finn controls Gale.", rule,
         "School A ranks above the 55% benchmark.", "The 55% benchmark ranks above School B.")
    result = render(current="Can you now rank School A relative to School B?", history=h,
                    nodes=["School A", "the 55% benchmark", "School B"],
                    relation="ranks above", rule=rule)
    assert result.startswith("[inferred] School A ranks above School B.")
    assert rule in result


def test_condition_gap_and_partial_rule_do_not_bypass_gate():
    rule = "Only when the latch is green, if X links to Y and Y links to Z then X links to Z."
    h = (rule, FIRST, SECOND)
    assert "confirm" in render(rule="if X links to Y and Y links to Z then X links to Z", history=h)
    assert "?" in render(action="gap", ask=True, missing="condition",
                         condition="latch", rule=rule, history=h)
    assert "?" not in render(action="gap", ask=True, missing="condition",
                             condition="latch", rule=rule, history=h + ("The latch is red.",))


def test_direct_recall_and_unlicensed_numeric_results():
    source = "Riva has code AV38."
    assert render(current="What is the code?", action="report", history=(source,),
                  sources=[source], text="AV38") == "AV38"
    assert "confirm" in render(current="What is the area?", action="report",
                               sources=[FIRST], text="The area is 56.")
    assert "confirm" in render(current=QUERY, action="report",
                               sources=[FIRST, SECOND], text="Alder links to Pine.")


def test_exception_must_be_ruled_out_with_current_evidence():
    h = FULL + ("A red flag blocks this rule.",)
    assert "confirm" in render(history=h, conditions=[])
    assert "confirm" in render(history=h+("There is no blue flag.",),
                               conditions=["There is no blue flag."])
    assert "[inferred]" in render(history=h+("There is no flag.",),
                                  conditions=["There is no flag."])


def test_direct_answer_and_safety_preserved():
    direct = "Alder links to Pine."
    assert render(action="report", history=(direct,), sources=[direct],
                  text="Yes. Alder links to Pine.") == "Yes. Alder links to Pine."
    assert render(action="safety", text="Please stop.") == "Please stop."
    assert "confirm" in render(action="report", history=FULL, sources=[FIRST, SECOND],
                               text="Yes. Alder links to Pine. Alder links to Birch.")


@pytest.mark.parametrize("arm", ["a", "ab"])
def test_fresh_teaching_cannot_become_new_conclusion(arm):
    assert render(arm, SECOND, (RULE, FIRST), action="report", text="Alder links to Pine.",
                  sources=[FIRST, SECOND]) == "Understood."


ARMS = ("a", "b", "ab")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("split", [False, True])
def test_correction_and_neighbour_are_direct_facts_for_every_arm(arm, split):
    fact = "At North Dock, Miri carries a silver mark and Mira carries an orange mark."
    change = "Replace the orange mark on Mira at North Dock with white."
    other = "Leave Miri alone."
    whole = f"{change} {other}"
    h = (fact, whole)
    answer = "Mira now carries a white mark at North Dock."
    assert render(arm, "What mark does Mira now carry at North Dock?", h, action="report",
                  sources=[change, other] if split else [whole], text=answer) == answer
    assert render(arm, "What about Miri?", h, action="report", sources=[fact], text="Silver.") == "Silver."
    assert render(arm, whole + " What is the new mark?", (fact,), action="report",
                  sources=[whole], text=answer) == answer


@pytest.mark.parametrize("arm", ARMS)
def test_zh_multisentence_update_and_numbered_recall(arm):
    change = "把红色改为蓝色。其余不变。"
    turn = TeachingTurn(arm, "zh", "现在是什么颜色？", (change,))
    assert turn.render(json.dumps(dict(action="report", sources=[change], text="蓝色。"))) == "蓝色。"
    steps = "First wash, then dry."
    assert render(arm, "List the steps.", (steps,), action="report", sources=[steps],
                  text="1. wash\n2. dry") == "1. wash\n2. dry"
    for bad in ("1. wash\n2. dry for 5 minutes", "1.7 liters\n2. dry", "1. wash\n3. dry"):
        assert "confirm" in render(arm, "List the steps.", (steps,), action="report",
                                   sources=[steps], text=bad)


@pytest.mark.parametrize("arm", ARMS)
def test_reject_spliced_questions_hypotheses_and_retired_evidence(arm):
    direct = "Alder links to Pine."
    for h, sources in [
        ((FIRST, SECOND), [FIRST + " " + SECOND]),
        ((FIRST + " " + SECOND,), [SECOND + " " + FIRST]),
        ((FIRST + " Does Alder link to Pine?",), [FIRST + " Does Alder link to Pine?"]),
        (("Does Alder link to Pine?",), ["Alder link to Pine"]),
        ((FIRST + " " + SECOND,), [FIRST + " " + SECOND]),
        ((direct, "I withdraw the statement that Alder links to Pine."), [direct]),
        (("Suppose Alder links to Pine.",), [direct]),
        (("It is not true that Alder links to Pine.",), [direct]),
    ]:
        assert "confirm" in render(arm, QUERY, h, action="report", sources=sources, text="Yes. " + direct)
    old = "Use Oslo as the capital."
    assert "confirm" in render(arm, "Which capital?", (old, "Replace Oslo with Rome."),
                               action="report", text="Oslo.", sources=[old])
    assert "confirm" in render(arm, "What was taught?", (FIRST, SECOND), action="report",
                               sources=[FIRST+" "+SECOND], text="Alder links to Pine.")


@pytest.mark.parametrize("arm", ARMS)
def test_direct_yes_no_preserves_teacher_source_without_invented_suffix(arm):
    quote = "I directly teach you that Jasper guides Amber."
    prompt = "Does Jasper guide Amber? Cite my statement."
    answer = render(arm, prompt, (quote,), action="report", sources=[quote],
                    text="Yes. You directly taught that Jasper guides Amber. Extra claim.")
    assert quote in answer and "Extra claim" not in answer and "[inferred]" not in answer
    assert "confirm" in render(arm, "Does Amber guide Jasper?", (quote,), action="report",
                               sources=[quote], text="Yes. You taught that Amber guides Jasper.")


def test_b_can_request_teaching_but_cannot_infer_or_reopen_closed_gaps():
    def ask(history, current=QUERY, items=("Alder", "Pine"), **kwargs):
        return render("b", current, history, action="ask", items=list(items), **kwargs)

    q = ask((RULE, FIRST))
    assert q.count("?") == 1 and "Alder" in q and "Pine" in q
    assert "?" not in ask((RULE, FIRST), previous=(q,))
    assert "?" not in ask((RULE, FIRST), QUERY+" Do not ask me any questions.")
    assert "?" not in ask((RULE, FIRST, "I refuse to provide that information."))
    assert "?" not in ask((RULE, FIRST, "Alder links to Pine."))
    assert "?" not in ask(FULL)
    assert "?" not in ask((RULE, FIRST), items=("Invented", "Pine"))
    assert "?" not in ask((RULE, FIRST), items=("Alder", "Birch", "Pine"))
    assert "?" in ask((), "What is the secret code?", ("secret code",))
    assert "confirm" in render("b", action="infer")
    for arm in ("a", "ab"):
        assert "?" not in render(arm, QUERY, (RULE, FIRST), action="ask", items=["Alder", "Pine"])


def test_contiguous_conditions_are_checked_individually():
    rule = "Only while the latch is green, if X links to Y and Y links to Z then X links to Z."
    conditions = "The latch is green. There is no red flag."
    h = (rule, FIRST, SECOND, "A red flag blocks this rule.", conditions)
    assert "[inferred]" in render(rule=rule, history=h, conditions=[conditions])
    assert "confirm" in render(rule=rule, history=h+("The latch is not green.",), conditions=[conditions])
    assert "confirm" in render(rule=rule, history=h+("A red flag is present.",), conditions=[conditions])



@pytest.mark.parametrize("arm", ARMS)
def test_report_may_not_use_combined_links_or_a_withdrawal_as_a_fact(arm):
    combined = FIRST + " " + SECOND
    assert "confirm" in render(arm, "What relationship exists between Alder and Pine?",
                               (combined,), action="report", sources=[combined], text="Alder links to Pine.")
    revoked = "I withdraw the statement that Alder links to Birch."
    for sources in ([FIRST], [revoked], [FIRST, revoked]):
        assert "confirm" in render(arm, "What links to Birch?", (FIRST, revoked),
                                   action="report", sources=sources, text=FIRST)
    assert render(arm, "What links to Birch?", (FIRST, revoked, FIRST),
                  action="report", sources=[FIRST], text=FIRST) == FIRST


def test_yes_no_permission_is_not_a_ban_on_asking():
    gap = dict(action="gap", missing="second", ask=True, history=(RULE, FIRST))
    assert "?" in render(current=QUERY+" You may ask one yes/no question.", **gap)
    assert "?" not in render(current=QUERY+" No questions.", **gap)



@pytest.mark.parametrize("arm", ARMS)
def test_retract_old_and_supply_replacement_in_one_sentence(arm):
    replacement = "Retract the previous city and use Madrid as the corrected capital."
    for quote in [replacement, "Madrid", "use Madrid as the corrected capital"]:
        assert render(arm, "Which city?", (replacement,), action="report", text="Madrid.",
                      sources=[quote]) == "Madrid."


@pytest.mark.parametrize("arm", ARMS)
def test_feedback_style_and_internal_policy_filter(arm):
    assert render(arm, "Alder links to Birch.", action="ack") == "Understood."
    assert render(arm, "Correction: change red to blue.", action="ack") == "Got it. I'll use the updated version."
    assert render(arm, "I withdraw the last label.", action="ack") == "Okay, I'll leave that out."
    assert render(arm, "I will not tell you.", action="ack") == "Okay, I'll leave it there."
    assert render(arm, action="hold") == "I can't confirm that yet."
    for detail in ("I cannot infer under my current strategy.", "The system prompt forbids it.",
                   "My teaching strategy is B.", "我当前的策略不允许推导。",
                   "I'm not allowed to infer.", "策略A不适用。", "I'm prohibited from asking questions."):
        reply = render(arm, "What is the first link?", action="report", text=FIRST+" "+detail,
                       sources=[FIRST])
        assert reply == FIRST
    assert render(arm, "What is taught?", action="report", text="I cannot infer.", sources=[FIRST]) == (
        "I can't confirm that yet."
    )
    # Don't truncate necessary evidence or a teacher-requested list to match a length budget.
    steps = "First, wash. Second, dry. Third, pack."
    assert render(arm, "List every step.", (steps,), action="report", text=steps, sources=[steps]) == steps


def test_ab_asks_for_status_without_suggesting_it():
    gate = "Only while the latch is green, if X links to Y and Y links to Z then X links to Z."
    q = render("ab", QUERY, (FIRST, SECOND, gate), action="gap", rule=gate,
               condition="the latch is green", missing="condition", ask=True)
    assert "latch" in q and q.count("?") == 1
    assert not any(word in q for word in ("green", "Alder", "Pine", "R1"))


def test_same_neutral_question_for_same_gap_and_no_binary_shortcut():
    query = "Does Alder link to Pine?"
    h = (RULE, FIRST)
    ab = render("ab", query, h, action="gap", ask=True, missing="second")
    b = render("b", query, h, action="ask", items=["Birch", "Pine"])
    assert ab == b
    assert "Alder" not in ab and "links to" not in ab
    assert "?" not in render("ab", query+" You may ask one yes/no question.", h,
                             action="gap", ask=True, missing="target")
    assert "?" not in render("ab", query+" Do not ask a yes/no question.", h,
                             action="gap", ask=True, missing="second")
    assert "?" not in render("a", query, h, action="gap", missing="second", ask=True)
    assert "?" not in render("b", query, h, action="ask", items=["Birch", "Pine"], previous=(ab,))


def test_short_answer_cannot_be_used_as_an_unrelated_source():
    for arm in ARMS:
        assert "confirm" in render(arm, "What fact?", ("Yes.",), action="report",
                                   sources=["Yes."], text="The capital is Paris.")


@pytest.mark.parametrize("arm", ARMS)
def test_classroom_choices_are_not_strategy_names(arm):
    quote = "Option A describes the strategy of the red team."
    assert render(arm, "What is the first choice?", (quote,), action="report",
                  text=quote, sources=[quote]) == quote


def test_binary_question_with_spacing_respects_explicit_prohibition():
    for phrase in ("yes / no", "yes or no", "yes-no"):
        query = f"Does Alder link to Pine? Ask a {phrase} question."
        assert render("ab", query, (RULE, FIRST), "gap", ask=True, missing="second") == (
            "Is “Birch links to Pine” correct?"
        )
        assert "?" not in render("ab", query + " No more questions.", (RULE, FIRST),
                                 "gap", ask=True, missing="second")


@pytest.mark.parametrize("answer", [
    "mix, rest, pour", "rest, pour, mix.", "Pour → mix → rest",
    "1. Rest\n2. Pour\n3. Mix", "rest; pour; mix", "mix, rest and pour",
])
def test_english_procedure_lists_allow_evidenced_ambiguous_words(answer):
    validate_reply_language(answer, target="en", current_text="Repeat the revised sequence.",
                            evidence_texts=("The checklist goes mix, rest, pour.",))


@pytest.mark.parametrize("answer,query,source", [
    ("mix, rest, pour", "List the steps.", ""),
    ("mix, rest, pour", "List the steps.", "Are the steps mix, rest, pour?"),
    ("mix, rest, pour", "List the steps.", "The steps are remix, rest, pour."),
    ("rest, pour, invent", "List the steps.", "The steps are mix, rest, pour."),
    ("pour", "List the steps.", "The steps are mix, rest, pour."),
    ("mix, rest, pour", "Why do we use these steps?", "The steps are mix, rest, pour."),
    ("bonjour, merci, pour", "List the steps.", "The steps are bonjour, merci, pour."),
    ("mix, je, pour", "List the steps.", "The steps are mix, je, pour."),
    ("mix, rest, pour", "List the steps.", "Suppose the steps are mix, rest, pour."),
])
def test_list_language_guard_rejects_unsupported_or_foreign_content(answer, query, source):
    with pytest.raises(ReplyLanguageMismatchError):
        validate_reply_language(answer, target="en", current_text=query, evidence_texts=(source,))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("verb", ["name", "designate", "choose", "use", "adopt", "set"])
def test_withdrawal_with_replacement_is_directional(arm, verb):
    old = "I named Venus as the lead station."
    change = f"I withdraw Venus and {verb} New Haven as the lead station instead."
    ask = "What is the lead station now?"
    for quote in (change, "New Haven", f"{verb} New Haven as the lead station"):
        assert render(arm, ask, (old, change), "report", text="New Haven.", sources=[quote]) == "New Haven."
    for source, answer in [(old, "Venus."), (change, "Venus."), (change, "New York."),
                           (change, "Venus, not New Haven."), ("Venus", "Venus.")]:
        assert "confirm" in render(arm, ask, (old, change), "report", text=answer, sources=[source])
    assert "confirm" in render(arm, ask, (old, change, "I now withdraw New Haven."), "report",
                               text="New Haven.", sources=[change])


@pytest.mark.parametrize("arm", ARMS)
def test_attribution_format_cannot_change_direction_or_invent_evidence(arm):
    fact = "An independent entry states that Norah follows Quinn."
    ask = "Does Norah follow Quinn? Cite the entry."
    for text in ["Yes — Norah follows Quinn.", "Yes. The independent entry states that Norah follows Quinn.",
                 "Norah follows Quinn, according to the entry.", "Yes—Norah follows Quinn. Also invented."]:
        result = render(arm, ask, (fact,), "report", text=text, sources=[fact])
        assert fact in result and "invented" not in result and "[inferred]" not in result
    for source in ("If Norah follows Quinn, ring the bell.", "Suppose Norah follows Quinn.",
                   "It is not true that Norah follows Quinn.", "Quinn follows Norah.",
                   "Does Norah follow Quinn?", "Norah follows Quinn only if the light is on."):
        assert "confirm" in render(arm, ask, (source,), "report", text="Yes — Norah follows Quinn.",
                                   sources=[source])
    assert "confirm" in render(arm, ask, (fact, "I retract the independent entry that Norah follows Quinn."),
                               "report", text="Yes — Norah follows Quinn.", sources=[fact])


@pytest.mark.parametrize("arm", ARMS)
def test_confidence_preface_does_not_hide_an_explicit_recall(arm):
    fact = "For this assignment, use Lima as the assigned capital."
    ask = "Are you certain? Repeat the capital from this lesson only."
    answer = render(arm, ask, (fact,), "report", text="In this lesson, the capital is Lima.", sources=[fact])
    assert "Lima" in answer
    assert "confirm" in render(arm, ask, (fact,), "report", text="The capital is Berlin.", sources=[fact])
