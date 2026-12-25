"""V14.8G. Structural request boundaries only. No facts or permissions."""
from dataclasses import dataclass
import re

_OPEN = {"“": "”", "‘": "’", "「": "」", "『": "』", "«": "»",
         '"': '"', "'": "'", "`": "`"}
_LABEL = r"[A-ZＡ-Ｚ]|[0-9０-９]{1,2}"
_MARK = re.compile(
    r"(?:(?<!\S)|(?<=[。！？!?：:；;／/，,、.]))"
    r"(?P<open>[(（\[]?)(?P<label>" + _LABEL + r")"
    r"(?P<end>[)）\]、]|[.．:：](?![0-9０-９])|(?=[ \t　]))"
    r"[ \t　]*")
_DELIM = re.compile(r"[;/；／\n\r]")
_PAIRS = {"(": ")", "（": "）", "[": "]"}
_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def _outside(text):
    # One sentinel per original code point. Never promote quoted alternatives.
    chars, stack = list(text), []
    for i, ch in enumerate(text):
        inner = i > 0 and i+1 < len(text) and text[i-1].isalnum() and text[i+1].isalnum()
        if ch in "'’" and inner:
            continue
        if stack:
            chars[i] = "~"
            if ch == stack[-1]:
                stack.pop()
            elif ch in _OPEN and ch not in "'\"`":
                stack.append(_OPEN[ch])
        elif ch in _OPEN:
            chars[i] = "~"
            stack.append(_OPEN[ch])
    return "".join(chars), bool(stack)


@dataclass(frozen=True)
class Layout:
    status: str
    # Original offsets, with label and value stored separately.
    spans: tuple = ()

    def options(self, text):
        return {text[a:b]: text[c:d] for a,b,c,d in self.spans}

    def covered(self, text, parts):
        # The independently partitioned options must cover exactly the same
        # suffix, modulo whitespace and list separators between entries.
        ranges = [(p["start"], p["end"]) for p in parts if p["role"] == "options"]
        if not self.spans or not ranges:
            return False
        start = self.spans[0][0]
        if start and text[start-1] in _PAIRS:
            start -= 1
        if ranges[0][0] != start or ranges[-1][1] != self.spans[-1][3]:
            return False
        return all(any(i <= a and d <= j for i,j in ranges) for a,_,_,d in self.spans) and all(
            not text[b:c].strip(" \r\t\n　;/；／") for (_,b),(c,_) in zip(ranges,ranges[1:]))


def _rank(label):
    if label.isdigit():
        return "digit", int(label.translate(_DIGITS))
    return "letter", ord(label) - (ord("Ａ") if label >= "Ａ" else ord("A"))


def parse(text):
    """Require a stem, a complete run of labels, and unambiguous boundaries."""
    outside, unclosed = _outside(text)
    marks = [m for m in _MARK.finditer(outside)
             if not (m.start() >= 2 and outside[m.start()-2].isdigit()
                     and outside[m.start()-1] in ":：.．" and m["label"].isdigit())]
    absent, uncertain = Layout("none"), Layout("ambiguous")
    if len(marks) < 2:
        return absent
    # Bare labels inside normal prose cannot introduce a new alternative.
    # Find the first structurally delimited pair, including duplicate labels.
    def separated(m):
        prefix = outside[:m.start()].rstrip(" \t　")
        return bool(prefix and prefix[-1] in ";/；／\r\n")
    def explicit(m):
        return bool(m["end"] or m["open"])
    if len(marks) > 80:
        return uncertain if _DELIM.search(outside) else absent
    indices = [i for i,m in enumerate(marks) if separated(m)]
    if not indices and sum(map(explicit, marks)) < 2:
        return absent
    if indices:
        j = next((i for i in indices if i > 0), None)
        if j is None:
            return absent
        candidates = [i for i in range(j) if explicit(marks[i]) == explicit(marks[j])]
        if not candidates:
            return uncertain
        # A time, variable or number inside the first alternative can
        # look like another marker. Prefer a clear sentence/list boundary.
        strong = [i for i in candidates if outside[:marks[i].start()].rstrip().endswith(
            (".", "。", "!", "！", "?", "？", ":", "：")) or separated(marks[i])]
        i = (strong or candidates)[-1]
        if i and separated(marks[i]) and any(separated(m) for m in marks[:i]):
            return uncertain
        chosen = [marks[i]] + [marks[k] for k in indices if k >= j]
        if any(explicit(m) and m not in chosen for m in marks[i:]):
            return uncertain
    else:
        chosen = [m for m in marks if explicit(m)]
    if not outside[:chosen[0].start()].strip():
        return absent
    if unclosed or len(chosen) > 20:
        return uncertain
    first, base = _rank(chosen[0]["label"])
    if first == "digit" and not explicit(chosen[0]):
        stem = outside[:chosen[0].start()].rstrip()
        if not stem.endswith((".", "。", "!", "！", "?", "？", ":", "：")):
            return uncertain
    spans, seen = [], set()
    for n, m in enumerate(chosen):
        if (_rank(m["label"]) != (first, base+n)
                or (m["open"] and _PAIRS[m["open"]] != m["end"])
                or explicit(m) != explicit(chosen[0])):
            return uncertain
        end = chosen[n+1].start() if n+1 < len(chosen) else len(text.rstrip())
        tail = outside[m.end():end].rstrip()
        if n+1 == len(chosen) and tail.endswith(("/", "／")):
            return uncertain
        if n+1 < len(chosen) and separated(chosen[n+1]):
            if tail.endswith((";", "；", "/", "／")):
                tail = tail[:-1].rstrip()
        if not tail or _DELIM.search(tail) or tail.startswith(("=", "+", "×", "÷")):
            return uncertain
        end = m.end() + len(tail)
        body = " ".join(text[m.end():end].split())
        identity = body.rstrip(".。")
        if not identity or identity in seen:
            return uncertain
        seen.add(identity)
        spans.append((*m.span("label"), m.end(), end))
    if first == "digit" and not explicit(chosen[0]) and all(
            re.fullmatch(r"[a-zA-Z]{1,2}|[%°℃]+", value) for value in seen):
        return uncertain
    return Layout("options", tuple(spans))


def describe(layout, intent, data, audit):
    """Keep response layout distinct from the proposed semantic action."""
    task = intent.kind if intent else "unknown"
    if intent and intent.update != "none":
        task = "write"
    elif data.get("action") in ("infer", "apply", "gap") or (intent and intent.evidence == "rule"):
        task = "rule"
    elif intent and intent.binary:
        task = "binary"
    elif intent and task == "relation" and intent.evidence == "direct":
        task = "explicit_relation"
    shape = audit.get("language", {}).get("shape")
    action = data.get("action")
    return dict(task=task, evidence=intent.evidence if intent else "",
                action=action if action in ("report", "apply", "infer", "gap", "ask", "ack",
                                            "hold", "clarify", "safety") else "unknown",
                shape=shape if shape in ("multiple", "single") else "unknown",
                layout=layout.status, spans=[list(s) for s in layout.spans],
                format="citation" if data.get("cite") or (intent and intent.purpose == "citation")
                else "list" if "format" in data else "choice" if layout.spans else "ordinary")


def multiple(audit, data):
    if audit.get("routing_revision") == 1:
        return audit.get("request_route", {}).get("shape") == "multiple"
    refs = data.get("sources")
    return (audit.get("language", {}).get("shape") == "multiple"
            or (isinstance(refs, list) and len(refs) > 1))


OPTIONS = """
Check each option in full against teaching before comparing labels. Match
the exact identifier at its original position. Reject if zero or multiple
options match, even when differently worded. Preserve actor, condition,
period, units and negation. Symbols name local roles only when the given
definitions explicitly establish that correspondence. Do not execute a
formula, use an option as a premise, or select by elimination. Do not treat
a request for a label as a license to infer.
"""

RELATIONS = """
For several explicitly taught relations, use one item per independent
relation and one complete statement per display segment in request order.
Each must be directly stated in its own source with the same participants
and direction. No chaining, inversions, inferred comparison or calculation.
"""


def direct_parts(reading, verdict, statements, *, trace=None):
    # Reuse the native direct-support rule on EACH cited item. Never pool
    # two premises to authorize a third edge or stitch clauses across rows.
    from backend.teaching_actions import _direct_source
    if len(reading.items) < 2 or len(verdict.segments) != len(reading.items):
        return False
    for i, (item, segment) in enumerate(zip(reading.items, verdict.segments), 1):
        claim = segment.text.strip().strip(" .。")
        if segment.items != [i] or not claim or not item.refs:
            return False
        if _direct_source(claim, [r.quote for r in item.refs], statements):
            if trace is not None:
                trace.append(dict(item=i, status="literal"))
            continue
        if trace is None:
            return False
        detail = dict(item=i, status="not_bound")
        trace.append(detail)
        if not _attribute(item, segment, statements, detail):
            return False
    return True


def _binding(turn, audit, label, reply, target):
    from hashlib import sha256
    import json
    from backend.knowledge import budget
    state = (turn.current, turn.strategy, target, label, reply, audit["selection"].get("label_only"),
             budget._context(audit))
    return sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def bind_label(turn, audit, label, reply):
    if audit.get("routing_revision") == 1:
        trace = audit["selection"]
        trace["binding"] = _binding(turn, audit, label, reply, turn.language)
        trace["label_span"] = next([a,b] for a,b,_,_ in audit["request_route"]["spans"]
                                   if turn.current[a:b] == label)


def bound(turn, audit, reply, target):
    trace = audit["selection"]
    pos = trace.get("label_span")
    return (bool(pos) and turn.current[slice(*pos)] == trace.get("label")
            and trace.get("binding") == _binding(turn, audit, trace["label"], reply, target))


SCOPE = """
Identify what each quantity measures and what each record describes,
including its scope or origin if requested. Keep the referent of a
duration, rate, unit or exception when removing it could change the
answer. When an item seems missing, check the explicit context, including
adjacent sentences and resolved references. Never deduce a missing link
from proximity, sequence, likely intent or an option. Report a real gap.
In a short answer do not require the repetition of a condition or label
already fixed unambiguously by the question. Check it against the source,
never treat it as teaching. Preserve the connections of unchanged fields
to their owners in the original row after a correction. The masked field
is unavailable, but cannot invalidate an independent neighboring field.
For questions about a claim's evidential status include the stated basis
and limits. A bare modal word does not report that context.
"""

ATTRIBUTE_READ = """
For each item optionally include "attribute":{"key":"...","value":"...",
"phrase":"..."}. Use this ONLY for a directly recorded attribute or
activity attached to an explicit key in the question, never a relation
between agents, a rule, causal link, comparison, negative, condition,
qualification, guess, reversal or derived relationship. Copy key verbatim
from BOTH request and evidence. Copy the shortest distinctive value and
one continuous teacher phrase explicitly linking both, with a single
reference. The value must be a different content word or phrase. Do not
combine independent assertions. Otherwise omit attribute.
"""

ATTRIBUTE_CHECK = """
Include explicit_attribute (boolean) on EACH segment. True ONLY if an
unqualified key and its value are directly linked in one quoted phrase
and the display restates exactly that binding, allowing grammatical
reordering. Independently reject changed roles, agency, direction, units,
conditions, attribution, uncertainty, timing or implicit inferences. A
directional relationship between agents is never an attribute. Reject
unrelated extra words that create a new claim. Word overlap alone is
insufficient. For other direct relationships use false and verify literal
support. Do not include the attribute object in your response.
"""


def _attribute(item, segment, statements, detail):
    """A nonliteral order is possible only for an explicitly keyed attribute.

    The reader and the full-display reviewer must agree. Neither a union
    of sources nor a single matching word ever suffices.
    """
    from backend.knowledge.grounding import unique
    from backend.knowledge.languages import NUMBER
    from backend.teaching_actions import _direct_source, _mentions, _statements

    link = getattr(item, "attribute", None)
    if (not link or len(item.refs) != 1 or not getattr(segment, "explicit_attribute", False)):
        return False
    ref, = item.refs
    key, value, phrase = link.key, link.value, link.phrase
    claim = segment.text.strip()
    if (not unique(item.request, key) or not unique(ref.quote, phrase)
            or not _direct_source(phrase, [ref.quote], statements)
            or len(_statements(phrase)) != 1 or len(_statements(claim)) != 1
            or any(c in phrase for c in ",，;；\n")
            or not all(v.strip() == v and re.search(r"\w", v) for v in (key,value,phrase))
            or NUMBER.findall(claim) != NUMBER.findall(phrase)):
        return False
    for name, text in (("source", phrase), ("display", claim)):
        if not all(unique(text, v) and _mentions(text, v) for v in (key, value)):
            return False
        a, b = text.index(key), text.index(value)
        if a < b+len(value) and b < a+len(key):
            return False
        detail[name] = [[a, a+len(key)], [b, b+len(value)]]
    # Reject an inversion with the same intervening predicate even when
    # a reviewer has mislabeled a directional statement as an attribute.
    source_order = phrase.index(key) < phrase.index(value)
    display_order = claim.index(key) < claim.index(value)
    if source_order != display_order:
        def between(text, pair):
            first, second = sorted(pair)
            return text[first[1]:second[0]].strip().casefold()
        middle = between(phrase, detail["source"])
        if middle and middle == between(claim, detail["display"]):
            return False
    start = ref.quote.index(phrase)
    detail.update(status="attribute", row=ref.row, phrase=[start,start+len(phrase)])
    return True

REPORT = """
For direct reports, preserve each actor, what is measured, the scope of
a quantity, and the stated basis and limits of uncertainty. Use the
language of the request unless otherwise specified. Keep identifiers
unchanged and translate role words. For several separately requested
associations, use one short self-contained statement per item, in order,
keeping the identifying key and the actual predicate from the evidence.
Do not introduce a manner, purpose, inference or assumption from a question.
Only directly taught associations may be reported.
Distinguish a request for the teacher's stated grounds from a request to
derive an explanation. A request remains a request even if negative or
rhetorical. Do not acknowledge it as teaching. For reported grounds state
each relevant source fact, without adding a causal inference. Use natural
target-language sentences, not foreign explanatory quotes. Keep the sense
of ambiguous words in context (groups vs places, data vs events), anonymity,
what a measurement is taken over and limits on the source's knowledge.
"""
