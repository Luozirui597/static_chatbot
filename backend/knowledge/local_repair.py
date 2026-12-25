"""Single-budget, extractive edits of independently located report items."""
from __future__ import annotations

from backend.knowledge import budget
from backend.knowledge.units import MASK
from backend.teaching_actions import _statements

GUIDE = """
Keep the original full segmentation even on a negative verdict. For
independently expressed items, prefer separate exact segments in question
order, including punctuation. Do not split a shared clause artificially.
Mark every affected item. A missing_item has no display segment at all.
Use missing_context, missing_condition or missing_contrast for a present
but incomplete statement. Distinguish the date of an object or record
from the date an action took place. For a wrong actor or polarity, unsafe
claim, ambiguity, or unsupported deduction always report that issue.
Do not propose a replacement.
"""

_OMISSIONS = {"missing_condition", "missing_context", "missing_contrast", "missing_item"}
_END = ".。;；"


def _sentence(quote, lesson):
    """Never expand beyond the already approved quote, even by one word."""
    if MASK in quote or len(_statements(quote)) != 1:
        return False
    value = quote.rstrip(_END)
    return bool(value) and any(value == part.rstrip(_END) for part in _statements(lesson))


def _isolated(n, refs, items):
    start, end = refs["span"]
    return not any(other["row"] == refs["row"] and start < other["span"][1]
                   and other["span"][0] < end
                   for i, item in enumerate(items, 1) if i != n for other in item["sources"])


def propose(text, reading, verdict, context, intent, audit, log, guard, supports):
    """Build all replacements together. No retrieval, new claims or alternate reader."""
    review = log["reviews"][-1]
    trace = log["local"] = dict(status="blocked", attempted=False)

    def stop(reason):
        trace["reason"] = reason
        return None

    if review["status"] != "semantic_guard" or not verdict:
        return stop(review["status"])
    if (intent.qualifier or intent.purpose in ("citation", "presentation")
            or context["corrections"] or audit.get("unresolved_fields")
            or audit.get("time_view") or audit.get("edit_links")
            or any(not item.refs for item in reading.items)):
        return stop("restricted_context")
    if not verdict.ready:
        return stop("language_pending")
    errors = {issue.item: issue.issue for issue in verdict.issues}
    if not errors or 0 in errors or len(errors) != len(verdict.issues):
        return stop("unbound_defect")
    affected = sorted(errors)
    trace["items"] = affected
    codes = set(errors.values())
    failed = set(review["failed"])
    if (not codes <= _OMISSIONS | {"wrong_time"}
            or not failed <= {"complete", "bound", "faithful"}
            or ("complete" in failed) != bool(codes & _OMISSIONS)
            or bool(failed & {"bound", "faithful"}) != ("wrong_time" in codes)):
        return stop("unsafe_or_inconsistent")
    if len(errors) >= len(reading.items):
        return stop("no_preserved_item")
    items = log["items"]
    sources = {}
    for n in affected:
        positions = items[n-1]["sources"]
        if len(positions) != 1 or positions[0]["role"] != "teaching":
            return stop("non_unique_source")
        ref = positions[0]
        if not _isolated(n, ref, items):
            return stop("shared_source")
        source = context["lessons"][ref["row"]]
        value = source[slice(*ref["span"])]
        if (value != reading.items[n-1].refs[0].quote or not _sentence(value, source)
                or guard(value, (value,))):
            return stop("incomplete_or_unsafe_source")
        sources[n] = value
    if len(set(sources.values())) != len(sources):
        return stop("duplicate_source")
    # Only whole independent statements can be replaced. Preserve every
    # other character, including whitespace between untouched statements.
    absent = {n for n, issue in errors.items() if issue == "missing_item"}
    expected = [[i] for i in range(1, len(items)+1) if i not in absent]
    spans = review.get("segments", [])
    if [seg["items"] for seg in spans] != expected:
        return stop("unbound_segment")
    old = {seg["items"][0]: seg["span"] for seg in spans}
    fragments = [text[slice(*s)] for s in old.values()]
    if fragments != _statements(text):
        return stop("coupled_text")
    # Insertion is allowed only at an unambiguous sentence boundary.
    ordered = [item["request"] for item in items]
    if any(a[1] > b[0] for a,b in zip(ordered, ordered[1:])) or any(
            context["question"].count(item.request) != 1 for item in reading.items):
        return stop("ambiguous_request")
    out, changes, cursor = "", [], 0
    for n in range(1, len(items)+1):
        if n in absent:
            pos = next((old[i][0] for i in old if i > n), len(text))
            start = end = pos
        else:
            start, end = old[n]
        out += text[cursor:start]
        cursor = end
        if n not in errors:
            out += text[start:end]
            continue
        replacement = sources[n]
        if n in absent:
            if out and not out.rstrip().endswith(tuple(_END)):
                return stop("missing_boundary")
            if n < len(items) and not replacement.endswith(tuple(_END)):
                return stop("missing_boundary")
            if out and not out[-1].isspace():
                out += " "
        elif text[end-1] in _END:
            replacement = replacement.rstrip(_END) + text[end-1]
        if replacement == text[start:end] or replacement.rstrip(_END) in text[:start]+text[end:]:
            return stop("unchanged_or_duplicate")
        changes.append(dict(item=n, original=[start, end], revised=[len(out), len(out)+len(replacement)],
                            source=items[n-1]["sources"][0]))
        out += replacement
        if n in absent and n < len(items):
            out += " "
    out += text[cursor:]
    if len(_statements(out)) != len(items) or guard(out, supports):
        return stop("invalid_assembly")
    if not budget.repair_once(audit, "draft_local"):
        return stop("shared_budget_used")
    trace.update(status="pending_review", attempted=True, changes=changes)
    return out


def confirmed(log, count):
    """A fresh full review must still bind each changed span to the same item."""
    trace = log["local"]
    review = log["reviews"][-1]
    segments = review.get("segments", [])
    if not review.get("ready"):
        trace.update(status="rejected", reason="language_pending")
        return False
    if ([part["items"] for part in segments] != [[n] for n in range(1, count+1)]
            or any(segments[c["item"]-1]["span"] != c["revised"] for c in trace["changes"])):
        trace.update(status="rejected", reason="changed_mapping")
        return False
    trace["status"] = "reviewed"
    return True
