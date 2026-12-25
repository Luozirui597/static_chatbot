"""Mixed-request presentation boundaries, tested on independent fixtures."""
import pytest

from backend.knowledge import current
from tests.test_adaptive_146 import FIELDS, YES, ask_case, fixture, split, text


@pytest.mark.parametrize("prefix,suffix", [("En français,",""), ("","in sequence."), ("按原文，","依次列出。")])
def test_whole_adjacent_format_parts(prefix, suffix):
    a,b="The glass tag is JQ-07.","The cotton tag is NM-32."
    items=[("lesson",a+" "+b)]
    if prefix:
        items.append(("format",prefix))
    items.append(("request","list both tags"))
    if suffix:
        items.append(("format",suffix))
    parts=split(*items)
    q=" ".join(x for _,x in items[1:])
    t=fixture(text(parts))
    data=dict(action="report",intent=dict(kind="recall",request=q,update="none"),
              sources=[a,b],format=dict(items=["JQ-07","NM-32"],separator=", ",count=2))
    reply,log,calls=ask_case(t,data,parts,YES,FIELDS)
    assert reply=="JQ-07, NM-32" and not t.intent.teaching
    assert log["current_evidence"]["request_alignment"]=="presentation_boundary"
    assert calls[-1][1]["lessons"]==[a+" "+b]


@pytest.mark.parametrize("role",["lesson","options","excluded","restriction","edit","request"])
def test_never_cross_other_boundary(role):
    parts=split((role,"part A"),("request","part B"))
    s=text(parts)
    spans=current.locate(s,current.Split(**parts).parts)
    assert not current.request_match(s,spans,s,True)


@pytest.mark.parametrize("proposal",["only show sizes","in order only show","show sizes","only"])
def test_partial_overlap_not_accepted(proposal):
    s="in order only show sizes"
    parts=split(("format","in order only"),("request","show sizes"))
    spans=current.locate(s,current.Split(**parts).parts)
    assert current.request_match(s,spans,proposal,True)==("exact" if proposal=="show sizes" else None)
    assert not current.request_match(s,spans,s,False)


@pytest.mark.parametrize("accept",[True,False])
def test_joint_exception_preserves_governing_sentence(accept):
    source="Except for staff, all visitors must register at the kiosk."
    q="Who is exempt and where must the others register?"
    t=fixture(source+" "+q)
    parts=split(("lesson",source),("request",q))
    data=dict(action="report",text=source,intent=dict(kind="recall",request=q,update="none"),
              sources=[source])
    selection=dict(focus="exception",parts=[dict(support=source,answer=a)
                   for a in ["staff","must register at the kiosk"]])
    from tests.test_adaptive_146 import audit
    log=audit()
    log["language"]["shape"]="multiple"
    reply,log,calls=ask_case(t,data,parts,YES,selection,dict(FIELDS,faithful=accept),log=log)
    assert calls[-1][1]["displayed"]==source
    assert reply==(source if accept else t.hold)


@pytest.mark.parametrize("punctuation", [".","。","！"])
def test_exact_full_sentences_with_terminators(punctuation):
    from tests.test_adaptive_146 import exercise, FRAME, CHECK, VERDICT
    facts=[p+punctuation for p in FRAME["premises"]]
    t, answer, log=exercise(dict(FRAME,facts=facts,premises=facts), CHECK, VERDICT)
    assert answer.startswith("[inferred]") and t.conclusion[1][1:]==facts
    assert log["subject_checks"]==CHECK


def test_fabricated_sentence_boundary_still_fails():
    from tests.test_adaptive_146 import exercise, FRAME
    t, answer, log=exercise(dict(FRAME,premises=[v+"。" for v in FRAME["premises"]]))
    assert answer==t.hold and log["binding_failure"]=="premise_span"


@pytest.mark.parametrize("failure",[None, "domain_only","applies_to_member","scope_preserved"])
def test_scoped_membership_requires_positive_domain_verdict(failure):
    from tests.test_adaptive_146 import exercise, VERDICT
    frame=dict(family="R3", rule="In this catalogue, all rings have dots.",scope_prefix="In this catalogue,",
               facts=["Ito is a ring."], nodes=["Ito"], parts=["rings","have dots","ring"],operation="")
    checks=dict(VERDICT, domain_only=True, applies_to_member=True, scope_preserved=True)
    if failure:
        checks[failure]=False
    t, answer, log=exercise(frame, checks,request="What does Ito have?")
    assert log["scope_span"]==[0,18]
    if failure:
        assert answer==t.hold and log["failed_checks"]==[failure]
    else:
        assert t.conclusion[0]=="In this catalogue, Ito have dots"
        assert answer.startswith("[inferred]")


@pytest.mark.parametrize("prefix",["In this catalogue","In a different catalogue,","all rings,"])
def test_unbound_scope_prefix_fails(prefix):
    from tests.test_adaptive_146 import exercise
    frame=dict(family="R3",rule="In this catalogue, all rings have dots.",scope_prefix=prefix,
               facts=["Ito is a ring."],nodes=["Ito"],parts=["rings","have dots","ring"],operation="")
    t, answer, log=exercise(frame,request="What does Ito have?")
    assert answer==t.hold and log["binding_failure"]=="scope_location"
