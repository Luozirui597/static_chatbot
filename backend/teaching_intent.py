"""Semantic proposals for ordinary API teaching. Never grant strategy privileges here."""
from __future__ import annotations

import re
from dataclasses import dataclass


# Only compare request/qualifier wording. Never normalize teaching, facts,
# replacements, rule citations, or the original message committed to storage.
_BOUNDARY = re.compile(r"(?<=[?!。？！;；])|(?<=\.)\s+|(?<![,，])\n")
_ENDING = " \t\r\n?!。？！\ufe0f" + "".join(map(chr, range(0x1F600, 0x1F650)))


def _request_key(text: str) -> str:
    text = text.strip().rstrip(_ENDING)
    text = re.sub(r"(?<=[a-zA-Z])’(?=[a-zA-Z])", "'", text)
    # A trailing English sentence stop is optional in prose. Keep numeric
    # punctuation, operators, identifier boundaries and internal clauses.
    text = re.sub(r"(?<=[A-Za-z一-鿿])\.$", "", text)
    text = re.sub(r"(?<!\d)[，,]+(?!\d)", ",", text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"(?<=[一-鿿,]) | (?=[一-鿿,])", "", text)


# Only recover an omitted, sentence-initial discourse marker. Never delete
# words from a premise, evidence span, restriction or the saved request.
_LEAD = re.compile(
    r"^(?:(?:[Oo][Kk](?:ay)?|[Ss]o|[Ww]ell|[Uu]m|[Uu]h)(?:[ ,，]+)"
    r"|(?:嗯+|呃+|那么|所以|好的|好吧|那个)[ ,，]*)"
)


def _same_request(proposed: str, original: str) -> bool:
    expected = _request_key(proposed)
    source = _request_key(original)
    if expected == source:
        return True
    # An English topic echo may repeat the same two endpoints. Require
    # both names again, in order, in the complete interrogative clause.
    echo = re.fullmatch(r"How about ([A-Z][\w-]*) to ([A-Z][\w-]*),\s*(.+)", source)
    if (echo and expected == echo[3] and re.fullmatch(
            r"(?i:does|can|is) " + re.escape(echo[1]) + r" [a-z]+(?: [a-z]+){0,3} "
            + re.escape(echo[2]), expected)):
        return True
    # At most two adjacent markers, e.g. "ok so". The remainder must match
    # in full, without moving the request past quotes or another sentence.
    for _ in range(2):
        lead = _LEAD.match(source)
        if not lead:
            return False
        source = source[lead.end():]
        if expected == source and len(expected) >= 3:
            return True
    return False


def _request_span(proposed: str, current: str, *, request: bool = False) -> str | None:
    """Recover only a unique, complete original span on a formatting mismatch."""
    if not proposed:
        return ""
    key = _request_key(proposed)
    if not key or not re.search(r"\w", key):
        return None
    if key == _request_key(current) or (request and _same_request(proposed, current)):
        return current.strip()
    if proposed in current:
        return proposed
    matches = [s.strip() for s in _BOUNDARY.split(current)
               if _request_key(s) == key or (request and _same_request(proposed, s))]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class Intent:
    kind: str
    request: str
    update: str
    teaching: str
    no_ask: bool
    no_infer: bool
    binary: bool = False
    retired: str = ""
    replacement: str = ""
    scope: str = ""
    evidence: str = ""
    qualifier: str = ""
    purpose: str = ""

    def covers_inference(self, current: str) -> bool:
        """Every extra sentence must be teaching or an accounted-for instruction."""
        if self.kind != "relation" or self.evidence != "rule" or self.no_infer:
            return False
        content = current.replace(self.teaching, "", 1) if self.teaching else current
        clauses = [s.strip() for s in _BOUNDARY.split(content) if re.search(r"\w", s)]
        if self.purpose == "restriction":
            return False
        if len(clauses) == 1:
            if not self.qualifier:
                return _same_request(self.request, clauses[0])
            # Presentation / question policy may share a sentence with the request.
            if self.purpose not in ("citation", "presentation", "question_policy"):
                return False
            rest = clauses[0].replace(self.qualifier, "", 1).strip(" ,，")
            return _same_request(self.request.strip(" ,，"), rest)
        if len(clauses) != 2 or not self.qualifier or self.purpose not in (
            "citation", "presentation", "question_policy"
        ):
            return False
        # Never infer from a question when the model ignored a second
        # instruction, even if it asserted that rule use was permitted.
        for i, clause in enumerate(clauses):
            if (_request_key(self.qualifier) == _request_key(clause)
                    and _same_request(self.request, clauses[1-i])):
                return True
        return False

    @classmethod
    def parse(cls, obj: object, current: str, history: tuple[str, ...]) -> Intent | None:
        if not isinstance(obj, dict):
            return None
        kind, update = obj.get("kind"), obj.get("update")
        if kind not in ("none", "recall", "relation", "clarify"):
            return None
        if update not in ("none", "teach", "correct", "reorder", "withdraw", "refuse", "confirm", "deny"):
            return None
        # Missing permission flags can only disable their own capability.
        # Explicit nulls, strings and numbers are malformed, never truth values.
        no_ask = obj.get("no_ask", True)
        no_infer = obj.get("no_infer", True)
        if type(no_ask) is not bool or type(no_infer) is not bool:
            return None
        evidence = obj.get("evidence", "")
        if evidence not in ("", "direct", "rule"):
            return None
        if type(obj.get("binary", False)) is not bool:
            return None
        fields = ("request", "teaching", "retired", "replacement", "scope", "qualifier", "purpose")
        if not all(isinstance(obj.get(k, ""), str) for k in fields):
            return None
        request, teaching, old, new, scope, qualifier, purpose = (obj.get(k, "").strip() for k in fields)
        request = _request_span(request, current, request=True)
        qualifier = _request_span(qualifier, current)
        if request is None or qualifier is None:
            return None
        # A proposal must point at this turn, not just some historical question.
        if kind == "none" and update == "teach":
            # A request to record something never grants answer permission.
            request = ""
        if bool(request) != (kind != "none"):
            return None
        if request and not re.search(r"\w", request):
            return None
        if request and any(request in s for s in re.findall(r'[“「"]([^”」"]+)[”」"]', current)):
            return None
        fact = update in ("teach", "correct", "reorder", "withdraw")
        if not fact and teaching:
            return None
        if fact:
            # A combined turn sometimes omits the redundant teaching field.
            # Recover only a complete, separate leading statement.
            if not teaching and request and current.rstrip().endswith(request):
                prefix = current.rstrip()[:-len(request)].rstrip()
                if prefix.endswith((".", "。", "!", "！")) and not re.search(r"[?？]", prefix):
                    teaching = prefix
            teaching = teaching or (current if not request else "")
            if not teaching or teaching not in current:
                return None
            if request:
                start, end = current.index(request), current.index(teaching)
                if start < end + len(teaching) and end < start + len(request):
                    return None
        if update in ("confirm", "deny") and request:
            return None
        if old or new or scope:
            if update not in ("correct", "withdraw") or max(map(len, (old, new, scope))) > 512:
                return None
            if (old and not any(old in m for m in (*history, teaching))) or new not in teaching:
                return None
            if scope and scope not in teaching:
                match = re.search(re.escape(scope), teaching, re.I)
                if not match:
                    return None
                scope = match.group()
            # Some acknowledgments quote the entire replacement clause.
            # Narrow only a complete, explicitly scoped scalar assignment,
            # never a substring of a name or an obsolete value.
            if scope and new and update == "correct":
                assignment = re.fullmatch(
                    re.escape(scope) + r"\s*(?:改成|改为|更正为)\s*([A-Za-z0-9][A-Za-z0-9_-]{0,63})", new)
                if assignment and re.search(r"(?:^|[，,。])\s*(?:把|将)?" + re.escape(new)
                                            + r"(?=\s*(?:[，,。]|$))", teaching):
                    new = assignment[1]
            if new and new.casefold() == old.casefold():
                return None
        return cls(kind, request, update, teaching, no_ask, no_infer,
                   obj.get("binary", False), old, new, scope, evidence, qualifier, purpose)


@dataclass(frozen=True)
class ListFormat:
    items: tuple[str, ...]
    separator: str
    case: str

    @classmethod
    def parse(cls, fmt: object) -> ListFormat | None:
        if not isinstance(fmt, dict):
            return None
        items = fmt.get("items")
        if not isinstance(items, list) or not 1 <= len(items) <= 32:
            return None
        count = fmt.get("count", len(items))
        if type(count) is not int or count != len(items):
            return None
        if not all(isinstance(i, str) and i.strip() and len(i) <= 160
                   and not re.search(r"[\r\n?？]", i) for i in items):
            return None
        separator = fmt.get("separator", ", ")
        if separator not in (", ", ",", "，", "、", " → ", "→", "; ", "；", "\n", " | ", " / "):
            return None
        case = fmt.get("case", "keep")
        if case not in ("keep", "lower", "upper"):
            return None
        return cls(tuple(i.strip() for i in items), separator, case)

    def render(self) -> str:
        text = self.separator.join(self.items)
        return {"keep": text, "lower": text.lower(), "upper": text.upper()}[self.case]
