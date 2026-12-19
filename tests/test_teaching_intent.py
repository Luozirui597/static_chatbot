"""V5 semantic proposals, independent of live model availability."""
import json

import pytest

from backend.reply_language import validate_reply_language
from backend.teaching_actions import TeachingTurn
from backend.teaching_followups import Dialogue
from backend.teaching_intent import Intent

ARMS = ("a", "b", "ab")
RULE = "If X follows Y and Y follows Z, then X follows Z."
FIRST = "Topaz follows Opal."
SECOND = "Opal follows Jade."
REQUEST = "I'd like your verdict on Topaz following Jade."
CHAIN = dict(rule=RULE, nodes=["Topaz", "Opal", "Jade"], relation="follows")
LIST = "The mould checklist goes mix, rest, pour."
FMT = dict(items=["mix", "rest", "pour"], case="lower", count=3, separator=", ")


def meaning(request="", kind="recall", **fields):
    return dict(dict(kind=kind if request else "none", request=request,
                     update="none", no_ask=False, no_infer=False, evidence="rule"), **fields)


def render(turn, intent, action="report", **data):
    return turn.render(json.dumps(dict(intent=intent, action=action, **data)))


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("query", [
    "Return only the three step names in the original order, lowercase and separated by commas.",
    "I'd like those three again, commas between them.",
    "The trio once more, please.", "刚才那三项，再来一遍。"
])
def test_equivalent_queries_need_no_trigger(arm, query):
    turn = TeachingTurn(arm, "en", query, (LIST,), require_intent=True)
    result = render(turn, meaning(query), sources=[LIST], format=FMT, text="extra explanation")
    assert result == "mix, rest, pour"
    validate_reply_language(result, target="en", current_text=query, evidence_texts=(LIST,),
                            verified_format=turn.verified_format)


@pytest.mark.parametrize("arm", ARMS)
def test_only_evidenced_items_can_be_formatted(arm):
    turn = TeachingTurn(arm, "en", REQUEST, (LIST,), require_intent=True)
    for fields in (dict(items=["mix", "rest", "invent"]), dict(count=True), dict(count=4),
                   dict(separator=" my answer "), dict(items=["mix", "rest", "pour?"])):
        assert render(turn, meaning(REQUEST), format={**FMT, **fields}, sources=[LIST]) == turn.hold
        assert turn.verified_format is None


@pytest.mark.parametrize("arm", ARMS)
def test_permission_is_not_derived_from_model_action(arm):
    turn = TeachingTurn(arm, "en", REQUEST, (RULE, FIRST, SECOND), require_intent=True)
    intent = meaning(REQUEST, "relation")
    assert render(turn, intent, "infer", **CHAIN).startswith("[inferred]") == (arm != "b")
    assert render(turn, dict(intent, no_infer=True), "infer", **CHAIN) == turn.hold
    assert render(turn, meaning(REQUEST), "infer", **CHAIN) == turn.hold
    assert render(turn, meaning(REQUEST), text="Topaz follows Jade.", sources=[FIRST, SECOND]) == turn.hold
    assert render(turn, intent, "infer", **dict(CHAIN, nodes=["Jade", "Opal", "Topaz"])) == turn.hold
    assert turn.render(json.dumps(dict(action="infer", **CHAIN))) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_no_early_action_even_when_prompt_contains_question(arm):
    turn = TeachingTurn(arm, "en", 'My example was "Does Topaz follow Jade?"', (RULE, FIRST, SECOND))
    assert render(turn, meaning("Does Topaz follow Jade?", "relation"), "infer", **CHAIN) == turn.hold
    turn = TeachingTurn(arm, "en", SECOND, (RULE, FIRST, REQUEST))
    assert render(turn, meaning(update="teach"), "infer", **CHAIN) == turn.ack
    assert render(turn, meaning(REQUEST, "relation"), "infer", **CHAIN) == turn.hold
    turn = TeachingTurn(arm, "en", SECOND+" "+REQUEST, (RULE, FIRST))
    proposal = meaning(REQUEST, "relation", update="teach", teaching=SECOND)
    assert render(turn, proposal, "infer", **CHAIN).startswith("[inferred]") == (arm != "b")
    assert render(turn, dict(proposal, teaching=turn.current), "infer", **CHAIN) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_single_gap_and_semantic_ban(arm):
    turn = TeachingTurn(arm, "en", REQUEST, (RULE, FIRST))
    fields = dict(action="gap", ask=True, missing="second", **CHAIN)
    if arm == "b":
        fields = dict(action="ask", items=["Opal", "Jade"])
    assert render(turn, meaning(REQUEST, "relation"), **fields).endswith("?") == (arm != "a")
    assert "?" not in render(turn, meaning(REQUEST, "relation", no_ask=True), **fields)
    assert "?" not in render(turn, meaning(REQUEST, "relation", no_ask="false"), **fields)


@pytest.mark.parametrize("arm", ARMS)
def test_semantic_revision_and_request_only_history(arm):
    old = "The depot is Alder."
    change = "Strike Alder from that slot. Elm takes its place."
    q = "The depot again, just the name."
    fix = meaning(q, update="correct", teaching=change, retired="Alder", replacement="Elm")
    turn = TeachingTurn(arm, "en", change+" "+q, (old,))
    assert render(turn, fix, value="Elm", sources=[change]) == "Elm"
    assert render(turn, fix, text="Alder", sources=[old]) == turn.hold
    assert render(turn, dict(fix, replacement="Paris"), value="Elm", sources=[change]) == turn.hold
    previous = "Consider whether the depot is Paris."
    annotation = Intent.parse(meaning(previous), previous, ())
    turn = TeachingTurn(arm, "en", q, (previous,), dialogue=Dialogue(intents=((1, annotation),)))
    assert render(turn, meaning(q), value="Paris", sources=[previous]) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_one_word_value_with_attribution_and_retracted_fact(arm):
    fact = "In this lesson, the capital of France is Berlin."
    q = "My capital again."
    turn = TeachingTurn(arm, "en", q, (fact,))
    answer = render(turn, meaning(q), text="According to this lesson, the capital of France is Berlin.",
                    sources=[fact])
    assert "Berlin" in answer
    assert render(turn, meaning(q), text="According to this lesson, the capital is Madrid.",
                  sources=[fact]) == turn.hold
    remove = "That Berlin entry is off the table."
    event = Intent.parse(meaning(update="withdraw", retired="Berlin"), remove, (fact,))
    turn = TeachingTurn(arm, "en", q, (fact, remove), dialogue=Dialogue(intents=((2, event),)))
    assert render(turn, meaning(q), text="Berlin", sources=[fact]) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_implicit_sources_require_one_teacher_statement(arm):
    q = "Those three again."
    for h, expected in [
        ((LIST,), True), ((LIST, LIST), False), (("Suppose " + LIST,), False),
        (("The steps are mix, rest.", "The last step is pour."), False)
    ]:
        annotations = tuple((i, Intent.parse(meaning(update="teach"), m, ())) for i, m in enumerate(h, 1))
        turn = TeachingTurn(arm, "en", q, h, dialogue=Dialogue(intents=annotations))
        assert (render(turn, meaning(q), format=FMT) == "mix, rest, pour") == expected
        assert render(turn, meaning(q), format=FMT, sources=["Invented."]) == turn.hold
        assert render(turn, meaning(q), format=FMT, sources=[]) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_short_values_must_match_context_and_remain_current(arm):
    fact = "The eastern depot is Torin."
    intro = Intent.parse(meaning(update="teach"), fact, ())
    for q, ok in [("My eastern depot again.", True), ("My western depot again.", False)]:
        turn = TeachingTurn(arm, "en", q, (fact,), dialogue=Dialogue(intents=((1, intro),)))
        assert (render(turn, meaning(q), value="Torin") == "Torin") == ok
        assert render(turn, meaning(q), value="Paris") == turn.hold
    change = "Neril takes the place of Torin at the eastern depot."
    request = "The eastern depot again."
    turn = TeachingTurn(arm, "en", change+" "+request, (fact,), dialogue=Dialogue(intents=((1, intro),)))
    intent = meaning(request, update="correct", retired="Torin", replacement="Neril")
    assert render(turn, intent, value="Neril", sources=[change]) == "Neril"
    assert render(turn, intent, value="Torin", sources=[fact]) == turn.hold
    assert render(turn, intent, value="Torin") == turn.hold


def test_list_reason_does_not_migrate_to_another_task():
    source = "The only reason I give is for wrap, to meet the blue standard."
    q = "Why do we label?"
    turn = TeachingTurn("b", "en", q, (source,))
    answer = "You haven’t given a reason for label. The only reason you gave is for wrap, to meet the blue standard."
    result = render(turn, meaning(q), text=answer, sources=[source])
    assert result in (turn.hold, source)
    assert "label" not in result


@pytest.mark.parametrize("separator", [", ", ",", "，", "、", " → ", "→", "; ", "；", "\n", " | ", " / "])
def test_validated_list_separators_preserve_language_checks(separator):
    q = "That trio again."
    turn = TeachingTurn("a", "en", q, (LIST,), require_intent=True)
    result = render(turn, meaning(q), format=dict(FMT, separator=separator), sources=[LIST])
    assert result == separator.join(FMT["items"])
    validate_reply_language(result, target="en", current_text=q, evidence_texts=(LIST,),
                            verified_format=turn.verified_format)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("mode", ["", "direct", "invalid", None])
def test_relation_requires_positive_permission_for_rule_evidence(arm, mode):
    q = "Does Topaz follow Jade? Stick strictly to verbatim facts."
    turn = TeachingTurn(arm, "en", q, (RULE, FIRST, SECOND), require_intent=True)
    intent = meaning(q, "relation", evidence=mode)
    assert render(turn, intent, "infer", **CHAIN) == turn.hold
    assert render(turn, intent, "gap", ask=True, missing="rule", **CHAIN) == turn.hold
    assert render(turn, intent, "ask", items=["Topaz follows Jade"]) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("new", ["Jupiter", "Cedar Grove"])
def test_scoped_replacement_is_not_a_new_answer(arm, new):
    old = "Record Mars as the entry."
    change = f"I withdraw Mars and name {new} as the entry instead."
    event = Intent.parse(meaning(update="correct", retired="Mars", replacement=new+" as the entry"),
                         change, (old,))
    q = "The latest entry, please."
    turn = TeachingTurn(arm, "en", q, (old, change), dialogue=Dialogue(intents=((2, event),)))
    assert render(turn, meaning(q), value=new, sources=[change]) == new
    for bad in ["Mars", "Cedar", "Grove", "Jupiter Two"]:
        assert render(turn, meaning(q), value=bad, sources=[change]) == turn.hold
    assert render(turn, meaning(q), value="Mars", sources=[old]) == turn.hold


@pytest.mark.parametrize("arm", ARMS)
def test_order_change_alone_can_reference_one_existing_list(arm):
    update = "Put mix last."
    q = "Three names again."
    event = Intent.parse(meaning(update="correct"), update, (LIST,))
    first = Intent.parse(meaning(update="teach"), LIST, ())
    turn = TeachingTurn(arm, "en", q, (LIST, update), dialogue=Dialogue(intents=((1, first), (2, event))))
    fmt = dict(FMT, items=["rest", "pour", "mix"])
    assert render(turn, meaning(q), sources=[update], format=fmt) == "rest, pour, mix"
    assert render(turn, meaning(q), sources=["Fabricated."], format=fmt) == turn.hold


@pytest.mark.parametrize("arm", ["a", "ab"])
def test_omitted_qualifier_cannot_grant_inference(arm):
    q = "Does Topaz follow Jade?"
    restriction = "Confine yourself to the facts as I gave them, with no additions."
    turn = TeachingTurn(arm, "en", q+" "+restriction, (RULE, FIRST, SECOND), require_intent=True)
    for fields in [{}, dict(qualifier=restriction, purpose="restriction"),
                   dict(qualifier="with no additions.", purpose="presentation")]:
        assert render(turn, meaning(q, "relation", **fields), "infer", **CHAIN) == turn.hold
    citation = "Explain your basis."
    turn = TeachingTurn(arm, "en", q+" "+citation, (RULE, FIRST, SECOND), require_intent=True)
    intent = meaning(q, "relation", qualifier=citation, purpose="citation")
    assert render(turn, intent, "infer", **CHAIN).startswith("[inferred] Topaz follows Jade.")


@pytest.mark.parametrize("arm", ["b", "ab"])
def test_relation_query_does_not_license_a_leading_binary_prompt(arm):
    turn = TeachingTurn(arm, "en", REQUEST, (RULE, FIRST), require_intent=True)
    action = dict(action="ask", items=["Opal","Jade"], relation="follows") if arm == "b" else dict(
        action="gap", missing="second", ask=True, **CHAIN)
    answer = render(turn, meaning(REQUEST, "relation", binary=True), **action)
    assert "if any" in answer and "follows" not in answer


@pytest.mark.parametrize("arm", ["b", "ab"])
@pytest.mark.parametrize("permission", [
    "A single question is fine.", "You may ask for one missing fact.", "One inquiry is OK."
])
def test_single_question_permission_is_not_a_binary_request(arm, permission):
    turn = TeachingTurn(arm, "en", REQUEST+" "+permission, (RULE, FIRST), require_intent=True)
    action = dict(action="ask", items=["Opal", "Jade"], relation="follows") if arm == "b" else dict(
        action="gap", missing="second", ask=True, **CHAIN)
    candidate = meaning(REQUEST, "relation", qualifier=permission, purpose="question_policy", binary=True)
    answer = render(turn, candidate, **action)
    assert answer == "What relationship, if any, is there between Opal and Jade?"
    assert turn.question is not None and not turn.question.proposition
