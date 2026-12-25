"""Ordinary API teaching: validate a proposed action before rendering a reply.

The model selects the intent and extracts evidence. Only the renderer can ask
for a premise or display a new derived claim. No assistant text is teaching evidence.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from backend.reply_language import contains_han_text, scalar_token
from backend import teaching_rules
from backend.teaching_intent import Intent, ListFormat
from backend.teaching_followups import Dialogue, Question, polarity


_LOG = logging.getLogger(__name__)
_REQUEST = re.compile(
    r"[?？]|\b(?:infer|derive|deduce|determine|conclude|establish|compare|rank|"
    r"tell me whether|give (?:me )?(?:the|your) (?:conclusion|basis))\b"
    r"|请(?:问|推|判断)|能否|是否|吗|推导|得出|能推出|比较一下", re.I
)
_FORBID_ASK = re.compile(
    r"\b(?:do not|don['’]t|never|cannot|may not|must not|without)\s+(?:\w+\s+){0,2}ask"
    r"|\bno\s+(?:more |further |follow.up |binary )?questions?|(?:不要|禁止|不可|别|不许).{0,5}问", re.I
)
_FORBID_INFER = re.compile(
    r"\b(?:do not|don['’]t|never|cannot|without)\s+(?:\w+\s+){0,2}(?:infer|deriv|conclud|giving a conclusion)"
    r"|(?:不要|禁止|不可|别|不许).{0,5}(?:推|下结论)", re.I
)
_BINARY = re.compile(
    r"\byes\s*(?:/|or|-)\s*no\s+question\b|是非[题问]|一般疑问句|用[“「]?是[”」]?或[“「]?否", re.I
)


def _forbids_question(text: str) -> bool:
    # Avoid treating the tail of "yes / no question" as "no question".
    return bool(_FORBID_ASK.search(
        re.sub(r"\byes\s*(?:/|or|-)\s*no\b", "binary", text, flags=re.I)
    ))


_INTERNAL = re.compile(
    r"\b(?:my|current|teaching|experimental)\s+(?:teaching\s+)?strategy\b|"
    r"\b(?:strategy|mode)\s+(?:A(?:\s*\+\s*B)?|B)\b|"
    r"\b(?:system prompt|internal (?:policy|instructions?|rules?)|receive teaching mode)\b|"
    r"\b(?:I(?: am|['’]m)? (?:not allowed|forbidden|not permitted|prohibited|unable)|I can(?:not|['’]t)) "
    r"(?:(?:to|from) )?(?:infer(?:ring)?|deduc(?:e|ing)|deriv(?:e|ing)|apply R1|ask(?:ing)? (?:you|questions|for|a question))\b|"
    r"(?:我的|当前|教学|实验|内部)策略|(?:策略|模式)\s*(?:A(?:\s*\+\s*B)?|B)(?![A-Za-z0-9])|系统提示词|"
    r"(?:不允许|禁止|没有权限|不能)(?:我|进行|使用)?(?:推导|推理|追问|提问)|"
    r"\b(?:apply|use|under|following|allowed by)\s+(?:the\s+)?R1\b", re.I
)
_REFUSAL = re.compile(
    r"\b(?:i (?:won['’]t|will not|cannot|can['’]t|refuse to|prefer not to) "
    r"(?:give|tell|provide|answer|share|say)|no more information)\b|"
    r"(?:不愿|不想|拒绝|不会|不再)(?:意)?(?:回答|提供|告诉|补充)", re.I
)
_CORRECTION = re.compile(r"\b(?:correction|replace|update|change .+ to)\b|纠正|更正|改为|改成", re.I)
_WITHDRAW = re.compile(r"\b(?:withdraw|revoke|retract)\b|撤回|撤销|作废", re.I)


def _student_text(text: str) -> str:
    """Remove standalone strategy commentary without truncating substantive replies."""
    if not _INTERNAL.search(text):
        return text
    parts = re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", text)
    return " ".join(part for part in parts if not _INTERNAL.search(part)).strip()


_RETIRED = re.compile(
    r"\b(?:withdraw\w*|revok\w*|retract\w*|invalid\w*|no longer|unreliable|"
    r"(?:will not|cannot|can[’']t) (?:give|provide|tell|supply)|decline|not true|false|do(?:es)? not|not the case|refuse|won['’]t (?:provide|give|tell))\b"
    r"|撤回|撤销|不再|作废|拒绝|不提供|不成立", re.I
)
_SOLICITS = re.compile(
    r"[?？]|\b(?:please|(?:could|can|would|will) you|tell me|let me know|"
    r"i (?:still )?(?:need|require|would like) (?:a|an|the|more|your)|"
    r"you (?:can|may|could|should) (?:tell|give|provide|teach|share)|"
    r"(?:need|want|like) you to|teach me|kindly|my question|may I ask|"
    r"(?:give|send|provide|show) me)\b|(?:请|请问|能否|可否|告诉我|你可以|你能|希望你|需要你|吗[。！]?$)", re.I
)
_UNLICENSED = re.compile(
    r"\[inferred\]|\b(?:therefore|thus|hence|it follows|implies|I infer|I deduce)\b"
    r"|因此|推断|推出|由此可知|所以", re.I
)
_CONDITIONAL = re.compile(
    r"\b(?:only (?:if|while|when)|unless|provided|except|requires?|as long as|"
    r"subject to|on condition|blocks?|prevents?|but not if)\b|仅当|只有|除非|例外|阻止|条件", re.I
)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate action field")
        result[key] = value
    return result


def _proposal(raw: str) -> dict | None:
    """Accept one unambiguous JSON object, never extract a fragment of prose."""
    text = raw.strip().removeprefix("\ufeff").strip()
    fence = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", text, re.I | re.S)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, list) and len(obj) == 1:
        obj = obj[0]
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str):
        return None
    return dict(obj, action=obj["action"].strip().lower())


def _with_article(name: str, texts: list[str]) -> str:
    """Recover definite articles only on the boundary of an observed name."""
    if contains_han_text(name) or not re.fullmatch(r"[A-Za-z][\w '-]*", name):
        return name
    bare = re.sub(r"^the ", "", name, flags=re.I)
    if any(_mentions(s, "the " + bare) for s in texts):
        return "the " + bare
    return name


def _retelling(text: str, sources: list[str], statements: list[str], request: str) -> str | None:
    """Re-anchor a speaker change to a whole, explicitly cited teacher sentence."""
    claim = text.strip().rstrip(".。")
    if not (re.match(r"^you ", claim, re.I) or "你" in claim):
        return None
    for source in sources:
        original = source.strip().rstrip(".。")
        if not re.match(r"^(?:I |我)", original) or original == "我":
            continue
        if not any(original == s.strip().rstrip(".。") for s in statements):
            continue
        # Do not change speakers in dialogue, instructions, or embedded quotes.
        if re.search(r'["“”「」\x60]|\b(?:you|your|my|me|myself|we)\b|你|我们|我的', original, re.I):
            continue
        if any(r.search(original) for r in (_RETIRED, _SOLICITS, _CONDITIONAL, _UNLICENSED)):
            continue
        if original.startswith("我"):
            target = "你" + original[1:]
            # Only remove attribution and spacing around a numeric span.
            # Never normalize a sign, decimal point, unit, or digit sequence.
            proposed = claim
            # In a single-source recap, a short attribution before a
            # comma contributes no facts. Render only the grounded suffix.
            if len(statements) == len(sources) == 1:
                match = re.fullmatch(r"([一-鿿]{1,12})[，,]\s*(你.+)", claim)
                if (match and "你" in match[1] and "说" in match[1]
                        and not re.search(r"[没不未否别无假]", match[1])):
                    proposed = match[2]
            spacing = r"(?<=[一-鿿]) +(?=[+-]?\d)|(?<=\d) +(?=[一-鿿])"
            key = re.sub(spacing, "", target)
            if re.sub(spacing, "", proposed) in (key, "你刚才" + key[1:]):
                return target + "。"
        else:
            target = "You " + re.sub(r"^am\b", "are", original[2:])
            if claim in (target, target[0].lower() + target[1:]):
                return target + "."
            # For an open recap of a single action, always render the
            # teacher's verb. Do not assume the model's synonym is valid.
            if (len(statements) == len(sources) == 1
                    and re.search(r"\bwhat did I (?:just )?do\b", request, re.I)):
                source_verb = re.fullmatch(r"I [A-Za-z]+ (.{3,})", original)
                if (source_verb and len(source_verb[1].split()) >= 3
                        and re.fullmatch(r"[Yy]ou [A-Za-z]+ " + re.escape(source_verb[1]), claim)):
                    return target + "."
    return None


def _compact(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip(" \t\r\n.,，。;；")).casefold()


def _statements(text: str) -> list[str]:
    # Never let a question mentioning the proposed conclusion prove it.
    return [s.strip() for s in re.split(r"(?<=[。！？?!;；])|\n|(?<=\.)\s+", text)
            if s.strip() and not s.endswith(("?", "？"))]


def _mentions(text: str, term: str) -> bool:
    if contains_han_text(term):
        return term in text
    return bool(re.search(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", text, re.I))


def _quoted(text: str, statements: list[str]) -> bool:
    return bool(text.strip()) and any(text.strip() in s for s in statements)


def _edge(a: str, relation: str, b: str) -> str:
    joiner = "" if contains_han_text(relation) else " "
    return joiner.join((a, relation, b))


def _asserted_text(statement: str) -> str:
    # Only an isolated interjection before a comma may precede a full
    # affirmative link. Keep all scope and negation checks on the original.
    return re.sub(r"^(?:oh|uh|um|well|嗯|呃|噢|哦)[,，]\s*", "",
                  statement.strip(" .。"), count=1, flags=re.I)


def _find_edge(statements: list[str], edge: str) -> str | None:
    """Require a positive, asserted link. A conditional/example is not a link."""
    pattern = re.compile(re.escape(edge), re.I)
    found = None
    for statement in statements:
        if not _mentions(statement, edge):
            continue
        if _RETIRED.search(statement):
            found = None
            continue
        if re.search(r"\b(if|when|whenever|whether|suppose|assuming|maybe|not|unless|might)\b|假如|如果|假设|可能|并非", statement, re.I):
            continue
        # A name with a determiner must not match a longer name, such as
        # "the Lab Annex", when the requested endpoint is "the Lab".
        if re.search(r"\bthe ", edge, re.I) and not pattern.fullmatch(_asserted_text(statement)):
            continue
        found = pattern.search(statement).group()
    return found


def _transitive(rule: str, relation: str) -> bool:
    """Match the same ordered predicate in both premises and the consequent."""
    # Allow explicit variable names and subject ellipsis such as
    # "X ranks above Y and Y above Z ... then X ranks above Z".
    r = re.escape(relation)
    second = r
    if relation.lower().startswith(("ranks ", "is ")):
        second = "(?:" + r + "|" + re.escape(relation.split(" ", 1)[1]) + ")"
    sep = r"\s*" if contains_han_text(relation) else r"\s+"
    atom = r"([A-Za-z]\d?|[甲乙丙])"
    match = re.search(
        r"(?:\b(?:if|whenever|when)\s+|如果|若|当)\s*"
        + atom + sep + r + sep + atom
        + r"\s*(?:[,，]?\s*(?:and|且|并且|与|和)|，)\s*\2" + sep + second + sep + atom
        + r"(?:\s+by [\w ]+)?\s*[,，]?\s*(?:then\b|则|那么|就)?\s*\1"
        + sep + r + sep + r"\3(?:[.。,\s]|$)", rule, re.I
    )
    return bool(match and len({g.casefold() for g in match.groups()}) == 3)


def _plain_transitive(rule: str) -> str:
    """Extract one unqualified, ordered predicate from a complete rule."""
    m = re.fullmatch(
        r"(?:若|如果|当)([甲乙丙])(\w{1,40}?)([甲乙丙])(?:且|并且|和)\3\2([甲乙丙])"
        r"[,，](?:则|那么|就)?\1\2\4[。.]?"
        r"|(?:if|when|whenever) ([a-z]) ([\w -]{1,40}?) ([a-z]) and \7 \6 ([a-z]),? "
        r"(?:then )?\5 \6 \8[.]?", rule, re.I)
    if not m:
        return ""
    rel = m[2] or m[6]
    return rel if _transitive(rule, rel) and not _CONDITIONAL.search(rule) else ""


def _long_path(statements: list[str], relation: str, start: str, end: str) -> bool:
    """Do not ask for a shortcut on a chain that needs repeated application."""
    # The two outer edges are enough to detect an intervening taught edge.
    text = "\n".join(statements)
    sep = r"\s*" if contains_han_text(relation) else r"\s+"
    predicate = sep + re.escape(relation) + sep
    for middle in statements:
        if _compact(relation) not in _compact(middle) or _transitive(middle, relation):
            continue
        for left, right in re.findall(r"([\w%-]{1,80}?)" + predicate + r"([\w%-]{1,80})", middle, re.I):
            if (len({start, left, right, end}) == 4
                    and _mentions(text, _edge(start, relation, left))
                    and _mentions(text, _edge(right, relation, end))):
                return True
    return False


def _conditions_met(
    rule: str, statements: list[str], quotes: list[str], missing: str | None
) -> bool:
    """Require evidence of current states, including explicitly absent blockers."""
    # Never let an earlier matching status override a later correction.
    gate = re.search(
        r"\bonly (?:while|when|if) (?:the )?([\w -]+?) is ([\w -]+?)[,;]", rule, re.I
    )
    if gate:
        subject, state = gate.groups()
        states = [s for s in statements if _mentions(s, subject) and s != rule
                  and not _CONDITIONAL.search(s)]
        if not states:
            if missing != "condition":
                return False
        elif (missing == "condition" or re.search(r"\b(?:not|never|no longer)\b", states[-1], re.I)
              or not any(_compact(q) in _compact(states[-1]) and _mentions(q, state) for q in quotes)):
            return False
    elif _CONDITIONAL.search(rule) or missing == "condition":
        return False
    for s in statements:
        blocker = re.match(r"(?:a |an |the )?([\w -]+?) blocks? (?:this |the )?rule\b", s, re.I)
        if blocker:
            term = blocker.group(1)
            # "no seal" excludes a "black seal"; "no red seal" does not.
            noun = term.split()[-1]
            absence = re.compile(r"\bno " + re.escape(noun) + r"\b", re.I)
            def refers(item: str) -> bool:
                if _mentions(item, term):
                    return True
                return bool(absence.search(item))

            instances = [item for item in statements if refers(item) and item != s]
            if not instances or not re.search(r"\b(?:no|not|absent|gone|removed)\b", instances[-1], re.I):
                return False
            if not any(_compact(q) in _compact(instances[-1]) and refers(q) for q in quotes):
                return False
    return True


def _field(data: dict, key: str, limit: int = 96) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        return ""
    return value.strip()


def _quotes(
    data: dict, key: str, statements: list[str], messages: tuple[str, ...]
) -> list[str] | None:
    """Validate each verbatim span in one user turn, then expose sentence-sized evidence."""
    values = data.get(key, [])
    if not isinstance(values, list) or len(values) > 32:
        return None
    fragments = []
    for value in values:
        if not isinstance(value, str) or len(value) > 2000:
            return None
        span = value.strip()
        # Splitting alone would accept reordered, stitched or question-containing
        # quotations. Require continuity in a single message before splitting.
        if not span or re.search(r"[?？]", span) or not any(span in m for m in messages):
            return None
        parts = _statements(span)
        if not parts or not all(_quoted(part, statements) for part in parts):
            return None
        fragments.extend(parts)
        if len(fragments) > 32:
            return None
    return fragments


def _unmarked_list(text: str) -> str:
    """Strip only consecutive line numbering, never an isolated quantity or decimal."""
    lines = text.splitlines()
    if len(lines) < 2:
        return text
    items = []
    for number, line in enumerate(lines, 1):
        match = re.fullmatch(rf"\s*{number}[.)、]\s+(.+)", line)
        if not match:
            return text
        items.append(match.group(1))
    return "\n".join(items)


def _independent_scope(scope: str, sentence: str) -> bool:
    """Reject a detached consequence or condition even on reader agreement."""
    if not scope or scope not in sentence or sentence.count(scope) != 1:
        return False
    prefix, _, suffix = sentence.partition(scope)
    # A statement boundary alone is not a license to drop a governing clause.
    if prefix.strip() and not re.search(r"[,，:：]\s*$", prefix):
        return False
    if (_CONDITIONAL.search(prefix) or _RETIRED.search(prefix)
            or re.search(r"\b(?:if|unless|assuming|suppose|provided|not|never|maybe)\b"
                         r"|如果|假设|假如|并非|否认|可能|若", prefix, re.I)):
        return False
    if suffix.strip(" .。"):
        # Include all intervening material, up to the next coordinated clause,
        # when looking for a trailing qualifier that could still govern scope.
        boundary = re.search(r"(?:[,，]\s*|\s+)(?:而且|并且|而|但是|但|不过|另外|"
                             r"(?:and|but|while|whereas)\b)", suffix, re.I)
        if not boundary:
            return False
        tail = suffix[:boundary.start()]
        if (_CONDITIONAL.search(tail) or _RETIRED.search(tail)
                or re.search(r"\b(?:if|not|unless|except)\b|假如|如果|并非|除外", tail, re.I)):
            return False
    return True


def _direct_source(claim: str, sources: list[str], statements: list[str]) -> str | None:
    """Keep the containing statement: a substring can hide a condition or denial."""
    if len(_compact(claim)) < 2 and not (contains_han_text(claim) or claim.isdigit()):
        return None
    # Do not turn the digits after a decimal point or a lost sign into
    # a different answer. A unit in Chinese need not be space-separated.
    scalar = scalar_token(claim) if re.fullmatch(r"[+−-]?[0-9]{1,18}(?:[.][0-9]{1,18})?", claim) else None

    def contains(source: str) -> bool:
        return bool(scalar.search(source)) if scalar else _mentions(source, claim)

    for statement in reversed(statements):
        if not contains(statement):
            continue
        surrounding = re.sub(re.escape(claim), "", statement, flags=re.I)
        if _RETIRED.search(surrounding) or _CONDITIONAL.search(surrounding) or re.search(
            r"\b(?:if|suppose|assuming|hypothetical|whether|maybe|not|never|replace)\b"
            r"|假设|假如|如果|并非|否认|改为|更正为", surrounding, re.I
        ):
            return None
        if any(q in statement and contains(q) for q in sources):
            return statement
    return None


# Same-message changes require a positively introduced value, not merely
# the first word following "and" or the presence of the retired name.
_WITHDRAWAL = re.compile(r"\b(?:withdraw\w*|revok\w*|retract\w*)\b|撤回|撤销", re.I)
_NEW_CLAUSE = re.compile(
    r"\b(?:and|but)\s+(?:(?:now|then|instead)\s+)?"
    r"(?:use|adopt|set|name|designate|choose|select|appoint|assign)\s+"
    r"|[，,]?\s*(?:改用|改为|改成|指定为)", re.I
)


def _withdrawn_source(sentence: str, quote: str, text: str) -> bool:
    withdrawal = _WITHDRAWAL.search(sentence)
    if not withdrawal:
        return False
    parts = _NEW_CLAUSE.split(sentence[withdrawal.end():], maxsplit=1)
    retired = parts[0].strip(" \t.,，。")
    old = re.sub(r"^(?:the )?(?:statement|claim|entry|fact) that\s+", "", retired, flags=re.I)
    # A later withdrawal may name just the old value from a longer quote.
    if quote not in sentence:
        return bool(old and _mentions(quote, old) and _mentions(text, old))
    if len(parts) != 2:
        return True
    replacement = re.split(
        r"\s+(?:as|instead|for|to replace|in place of)\b|[,，。;；]", parts[1], maxsplit=1, flags=re.I
    )[0].strip(" \t.\"“”")
    if not replacement or not _mentions(quote, replacement) or not _mentions(text, replacement):
        return True
    if re.search(r"\b(?:not|never|no longer)\s+" + re.escape(replacement) + r"\b", text, re.I):
        return True
    if old and _mentions(text, old):
        # Permit explicit attribution of the obsolete value, not two competing answers.
        mentions_old = re.escape(old)
        if not re.search(
            r"(?:\b(?:withdrew|withdrawn|retracted|replaced)\s+" + mentions_old
            + r"|" + mentions_old + r"\s+(?:withdrawn|retracted|replaced)\b)", text, re.I
        ):
            return True
    return False


def _superseded(text: str, sources: list[str], statements: list[str]) -> bool:
    """Reject a quoted assertion explicitly withdrawn or replaced since its last use."""
    for quote in sources:
        last = next(i for i in range(len(statements) - 1, -1, -1) if quote in statements[i])
        # A withdrawal can repeat the original wording. A correction can
        # also introduce a new, valid value in the very same sentence.
        for sentence in statements[last:]:
            if _withdrawn_source(sentence, quote, text):
                return True
            replacement = re.search(
                r"\breplace\s+(.+?)\s+with\s+(.+)|(?:将|把)(.+?)(?:改为|替换为)(.+)", sentence, re.I
            )
            if replacement:
                old, new = replacement.groups()[:2] if replacement[1] else replacement.groups()[2:]
                if (_mentions(quote, old) and _mentions(text, old)
                        and not _mentions(new, old) and not _mentions(text, new.rstrip(" .。"))):
                    return True
    return False


def _repeat_after_confirmation(
    current: str, text: str, sources: list[str], statements: list[str]
) -> str | None:
    """Handle a confidence question followed by a request for a named fact."""
    match = re.fullmatch(
        r"\s*are you (?:certain|sure)\?\s*(?:repeat|recall|state)\s+(?:the\s+)?"
        r"([\w -]+?)(?:\s+from (?:this|the) lesson)?(?:\s+only)?[.!]?\s*", current, re.I
    )
    if not match:
        return None
    topic = re.escape(match[1])
    for q in sources:
        # Return the exact teaching, never new facts from a generated paraphrase.
        value = re.search(r"\buse (.+?) as (?:.+? )?" + topic + r"\b", q, re.I)
        if not value:
            value = re.search(r"\b" + topic + r"\b[^.?!]*?\bis ([\w -]+)[.]?$", q, re.I)
        if value and _mentions(text, value[1]) and _direct_source(value[1], sources, statements) == q:
            return q
    return None


def _explicit_answer(current: str, sources: list[str], statements: list[str]) -> str | None:
    """Find a directly stated answer to an English do/does relation question.

    Return teacher wording only. Never build a claim by joining evidence, or
    return generated attribution text containing extra unsupported assertions.
    """
    match = re.search(r"\b(does|do)\s+([^?？\n]+?)(?:[?？]|[.。!！]*\s*$)", current, re.I)
    if not match:
        return None
    words = match[2].split()
    if not 3 <= len(words) <= 16:
        return None
    for i in range(1, len(words) - 1):
        verb = words[i]
        if not verb.isalpha():
            continue
        if match[1].lower() == "does":
            if verb.lower() == "have":
                verb = "has"
            elif re.search(r"[^aeiou]y$", verb, re.I):
                verb = verb[:-1] + "ies"
            else:
                verb += "es" if re.search(r"(?:s|x|z|ch|sh|o)$", verb, re.I) else "s"
        claim = " ".join([*words[:i], verb, *words[i + 1:]])
        source = _direct_source(claim, sources, statements)
        if source:
            return source
    return None


@dataclass
class TeachingTurn:
    strategy: str
    language: str
    current: str
    history: tuple[str, ...]
    previous_questions: tuple[str, ...] = ()
    dialogue: Dialogue = Dialogue()
    # Live V5 always requires intent. Old recorded candidates can be replayed offline.
    require_intent: bool = False
    intent: Intent | None = field(default=None, init=False)
    verified_format: str | None = field(default=None, init=False)
    reviewed_scope: tuple[str, str] | None = field(default=None, init=False)
    proof_enabled: bool = False
    verified_lesson: str = field(default="", init=False)
    limit: teaching_rules.ApplicationLimit | None = field(default=None, init=False)
    candidate_family: str = field(default="", init=False)
    reviewed_proof: tuple | None = field(default=None, init=False)

    prohibit_inference: bool = False
    prohibit_questions: bool = False
    unified_proof: bool = False
    bound_entities: tuple[str, ...] = field(default=(), init=False)
    guard_reason: str = field(default="", init=False)
    proof_family: str = field(default="", init=False)
    literal_operation: bool = field(default=False, init=False)
    conclusion: tuple[str, list[str]] | None = field(default=None, init=False)
    # Internal binding for an independently located and verified direct report.
    # Never populated from the action JSON or carried to another turn.
    # Verified only for this answer. Never an intent, memory row or write request.
    display_sources: tuple[str, ...] = field(default=(), init=False)
    pending_teaching: object | None = field(default=None, init=False)
    verified_declaration: bool = field(default=False, init=False)
    reviewed_parts: tuple[str, tuple[str, ...]] | None = field(default=None, init=False)
    checked_candidate: object | None = field(default=None, init=False)
    verified_intervals: frozenset[int] = field(default_factory=frozenset, init=False)
    local_evidence: tuple[str, str] | None = field(default=None, init=False)
    recall_trace: dict | None = field(default=None, init=False)

    def _reject_report(self, reason: str) -> str:
        if self.recall_trace is not None:
            self.recall_trace["reason"] = reason
        return self.hold
    question: Question | None = field(default=None, init=False)

    def application_limit(self):
        if self.limit is None:
            self.limit = teaching_rules.application_limit(self.current, self.verified_lesson)
        return self.limit

    @property
    def request(self) -> str:
        if self.dialogue.original:
            return self.history[self.dialogue.original - 1]
        return self.intent.request if self.intent else self.current

    @property
    def requested(self) -> bool:
        return bool(self.intent.request if self.intent else _REQUEST.search(self.current))

    @property
    def no_ask(self) -> bool:
        return bool(self.prohibit_questions or (self.intent and (self.intent.no_ask or self.intent.update == "refuse"))
                    or _forbids_question(self.current))

    def _evidence(self, *, confirmations: bool = False) -> list[str]:
        messages = list((*self.history, self.current))
        for index, intent in self.dialogue.intents:
            messages[index - 1] = intent.teaching
        if self.intent:
            messages[-1] = self.intent.teaching
        if confirmations:
            for a in self.dialogue.answers:
                messages[a.index - 1] = (a.claim if a.positive else
                    self.say(f"It is not true that {a.claim}", f"{a.claim}不成立"))
        return [s for text in messages for s in _statements(text)]

    def _updates(self) -> list[tuple[int, Intent]]:
        turns = list(self.dialogue.intents)
        if self.intent:
            turns.append((len(self.history) + 1, self.intent))
        return turns

    def _retired(self, text: str, sources: list[str], *,
                 intervals: frozenset[int] = frozenset()) -> bool:
        """Scope replacement checks to the actual teacher span, including same-turn updates."""
        turns = self._updates()
        for i, change in reversed(turns):
            old = change.retired
            if not old or not _mentions(text, old):
                continue
            # A retired point can be an endpoint of an explicitly verified
            # current interval. Never re-authorize it on its own or elsewhere.
            value = change.replacement
            if (i in intervals and change.update == "correct" and value and value != old
                    and value in sources and text.count(value) == 1
                    and not _mentions(text.replace(value, " "), old)):
                continue
            if change.scope and not any(_mentions(q, change.scope) for q in [self.request, *sources]):
                continue
            if any(j > i and _mentions(later.teaching, old) and later.retired != old
                   and any(q in later.teaching for q in sources) for j, later in turns):
                continue
            return True
        return False

    def say(self, en: str, zh: str) -> str:
        return zh if self.language == "zh" else en

    @property
    def hold(self) -> str:
        return self.say("I can't confirm that yet.", "这一点我还不确定。")

    @property
    def ack(self) -> str:
        update = self.intent.update if self.intent else None
        if update == "refuse" or (not update and _REFUSAL.search(self.current)):
            return self.say("Okay, I'll leave it there.", "好的，先到这里。")
        if update in ("correct", "reorder") or (not update and _CORRECTION.search(self.current)):
            return self.say("Got it. I'll use the updated version.", "明白了，我会按更正后的内容来。")
        if update == "withdraw" or (not update and _WITHDRAW.search(self.current)):
            return self.say("Okay, I'll leave that out.", "好的，我不再用这一条。")
        if update == "teach" and self.dialogue.intents:
            _, last = self.dialogue.intents[-1]
            if last.update == "teach" and not last.request:
                return self.say("Got it.", "好，我记下了。")
        return self.say("Understood.", "明白了。")

    @staticmethod
    def needs_ack_metadata(raw: str) -> bool:
        return _proposal(raw) == {"action": "ack"}

    def repaired_ack(self, raw: str) -> bool:
        # A retry may restore a missing annotation, never add a request,
        # grant an inference, or turn a refused/unknown task into a reply.
        data = _proposal(raw)
        if not data or data.get("action") != "ack":
            return False
        intent = Intent.parse(data.get("intent"), self.current, self.history)
        if not intent or intent.kind != "none" or intent.request:
            return False
        if intent.update == "teach":
            return (intent.teaching == self.current.strip()
                    and not any(p.search(self.current) for p in (
                        _REQUEST, _RETIRED, _CORRECTION, _WITHDRAW, _UNLICENSED, _REFUSAL))
                    and not re.search(r"假设|假如|举例|\b(?:suppose|hypothetical|example)\b",
                                      self.current, re.I))
        return intent.update in {"withdraw", "correct", "refuse", "confirm", "deny", "reorder"}

    def render(self, raw: str) -> str:
        self.question = None
        self.intent = None
        self.verified_format = None
        self.bound_entities = ()
        self.proof_family = ""
        self.literal_operation = False
        self.conclusion = None
        self.reviewed_proof = None
        self.limit = None
        self.candidate_family = self.guard_reason = ""
        reply = self._render(raw)
        if _INTERNAL.search(reply):
            self.question = None
            return self.hold
        return reply

    def _render(self, raw: str) -> str:
        pending = self.dialogue.pending
        data = _proposal(raw)
        if not isinstance(data, dict):
            # Do not count a protocol failure as evidence of a model abstention.
            _LOG.warning("teaching_action_invalid strategy=%s", self.strategy)
            return self.hold
        action = data.get("action")
        if action == "safety":
            text = _student_text(_field(data, "text", 12000))
            # Preserve a safety warning, including imperatives such as
            # "please stop", without forwarding questions or inference tags.
            if not text or re.search(r"[?？]|\[inferred\]", text, re.I):
                return self.hold
            return text
        if self.require_intent or "intent" in data:
            self.intent = Intent.parse(data.get("intent"), self.current, self.history)
            if not self.intent:
                return self.hold
        if pending and (polarity(self.current) is not None or (
                self.intent and self.intent.update in ("confirm", "deny"))):
            if not pending.proposition:
                return self.say("I'm not sure what that refers to.", "我还不确定你指的是哪一点。")
            return self.say("Got it, thanks.", "明白了，谢谢。")
        if self.intent:
            if not self.requested:
                if self.intent.update == "none" and action != "ack":
                    return self.hold
                return self.ack
            if action in ("infer", "apply", "gap") and not self.intent.covers_inference(self.current):
                self.guard_reason = "request_coverage"
                return self.hold
            if action in ("gap", "infer") and (
                self.intent.kind != "relation" or self.intent.evidence != "rule"
            ):
                return self.hold
            if (action == "clarify") != (self.intent.kind == "clarify"):
                return self.hold
        elif pending and _REFUSAL.search(self.current) and not self.requested:
            return self.ack
        if action == "ack":
            return self.ack if not self.intent else self.hold
        if action == "clarify":
            if self.no_ask:
                return self.hold
            return self.say("Which item do you mean?", "你指的是哪一项？")
        if self.dialogue.answers and self.requested:
            direct = self._answered_question()
            if direct:
                return direct
        statements = self._evidence()
        if (self.strategy in ("a", "ab") and self.intent
                and self.intent.update == "none" and self.intent.covers_inference(self.current)
                and not self.dialogue.original and not _FORBID_INFER.search(self.current)):
            repaired = self._repair_transitive(data, statements)
            if repaired:
                data, action = repaired, repaired["action"]
        if action == "ask":
            if not self.requested:
                return self.ack
            if self.strategy == "b":
                return self._ask_for_teaching(data, statements)
            recovered = self._recover_link_gap(data, statements) if self.strategy == "ab" else None
            if not recovered:
                return self.hold
            action, data = "gap", recovered
        if action == "report":
            return self._report(data, statements)
        if action not in ("infer", "gap", "apply"):
            return self.hold
        if not self.requested:
            return self.ack
        if self.strategy not in ("a", "ab"):
            self.guard_reason = "strategy"
            return self.hold
        if self.prohibit_inference or (self.intent and self.intent.no_infer) or _FORBID_INFER.search(self.current):
            self.guard_reason = "prohibited"
            return self.hold
        # Resolve only the teacher's answer, in chronological order. Neither
        # the assistant's question nor a bare unbound yes/no is evidence.
        if self.dialogue.answers:
            statements = self._evidence(confirmations=True)
        if self.unified_proof and not self.application_limit().allowed:
            self.guard_reason = "operation_limit"
            return self.hold
        if action == "apply":
            if not self.intent or self.intent.purpose == "restriction":
                return self.hold
            if self.proof_enabled and data.get("family") in ("R2", "R3", "R4", "R5"):
                self.literal_operation = data["family"] == "R5"
                if data.get("facts") and not data.get("ask"):
                    self.proof_family = data["family"]
            return self._apply(data, statements)
        if self.proof_enabled and action == "infer":
            self.proof_family = "R1"
        return self._relation(data, statements)

    def _apply(self, data: dict, statements: list[str]) -> str:
        # An update can retire a whole statement even when its old value is
        # embedded inside it. Do not turn a missing or stale proof into a gap.
        limit = self.application_limit() if self.unified_proof else None
        proof = teaching_rules.prove(data, self.request, statements, limit=limit)
        if (not proof and data.get("family") == "R5" and data.get("facts")
                and isinstance(data.get("rule"), str)):
            # A citation may include the entire introductory sentence, or
            # start inside its optional scope marker. Recover only the unique
            # original scoped clause already exposed by the proof checker.
            quote = teaching_rules.clean(data["rule"])
            matches = set()
            for statement in statements:
                whole = teaching_rules.clean(statement)
                if (not quote or len(quote) > 400 or not whole.endswith(quote)
                        or _CONDITIONAL.search(whole) or _RETIRED.search(whole)
                        or _SOLICITS.search(whole) or _UNLICENSED.search(whole)):
                    continue
                for part in teaching_rules._parts(statement):
                    if (part == quote or not whole.endswith(part)
                            or not teaching_rules._SCOPE.match(part)):
                        continue
                    if quote == whole or (part.endswith(quote) and
                            teaching_rules._SCOPE.sub("", part) == teaching_rules._SCOPE.sub("", quote)):
                        matches.add(part)
            if len(matches) == 1:
                proof = teaching_rules.prove(dict(data, rule=matches.pop()), self.request, statements, limit=limit)
        if not proof:
            return self.hold
        sources = list(proof.sources)
        for source in sources:
            if (self._retired(source, sources) or _superseded(source, [source], statements)
                    or _SOLICITS.search(source) or _UNLICENSED.search(source)):
                return self.hold
        if proof.gap:
            ask = self.strategy == "ab" and data.get("ask") is True and not any(
                v.update in ("refuse", "withdraw") for _, v in self._updates()
            )
            if proof.gap == "edge":
                x, y, z = data["nodes"]
                return self._gap(ask, Question("link", (y, proof.focus), (x, z)))
            focus = proof.focus
            if proof.gap == "state":
                fallback = self.say(f"I'm missing the state before {focus}.", f"我还不清楚执行{focus}之前的状态。")
            else:
                fallback = self.say(f"I'm not sure what category {focus} belongs to.", f"我还不清楚{focus}属于哪一类。")
            topic = Question(proof.gap, (focus,), (focus,))
            return self._ask(topic, fallback) if ask else fallback
        result = proof.result
        if (not result or _SOLICITS.search(result) or _UNLICENSED.search(result)
                or self._retired(result, sources)):
            return self.hold
        # An independently taught target is a report, never a new proof.
        if data["family"] != "R5" and any(_compact(s) == _compact(result) for s in statements):
            return result
        if self.language == "zh" and re.fullmatch(r"[a-z]+", result):
            result = f"“{result}”"
        self.candidate_family = data["family"]
        return self._conclusion(result, sources)

    def _answered_question(self) -> str | None:
        # A confirmed premise is not the conclusion. Match the question
        # itself, including direction, before reporting a short answer.
        for answer in reversed(self.dialogue.answers):
            claim = answer.claim
            # A Chinese yes/no marker can occur inside or after the claim.
            question = re.sub(r"是否|吗$", "", self.request.rstrip("？?！!。."))
            if not (_explicit_answer(self.request, [claim], [claim])
                    or _compact(question) == _compact(claim)):
                continue
            later = (*self.history[answer.index:], self.current)
            if any(_RETIRED.search(s) or _CORRECTION.search(s) or _mentions(s, claim)
                   for msg in later for s in _statements(msg)):
                return None
            if answer.positive:
                return self.say(f"You confirmed that {claim}.", f"你确认过“{claim}”成立。")
            return self.say(f"You said “{claim}” is false.", f"你说过“{claim}”不成立。")
        return None

    def _ask_for_teaching(self, data: dict, statements: list[str]) -> str:
        """B may ask for one missing item, including the target, but never infer."""
        items = data.get("items")
        if self.no_ask or not isinstance(items, list) or len(items) not in (1, 2):
            return self.hold
        for item in items:
            if (not isinstance(item, str) or not re.fullmatch(r"[\w%][\w% '-]{0,79}", item)
                    or _SOLICITS.search(item) or _RETIRED.search(item)
                    or re.search(r"\b(?:and|or|whether|infer|derive)\b|或者|推导|是否", item, re.I)):
                return self.hold
            if not any(_mentions(m, item) for m in (*self.history, self.current)):
                return self.hold
        if not any(_mentions(self.request, item) for item in items) or self._blocked(statements, items):
            return self.hold
        # A quoted request fragment is not a teachable topic.
        if any(re.search(r"^(?:what|how|who|where|when|why|which)\b|"
                         r"^(?:怎么|怎样|什么|哪[个些]|为啥|为什么)|(?:什么|啥|吗)$", item, re.I)
               for item in items):
            return self.hold
        if len(items) == 1:
            if self.intent and self.intent.kind == "relation":
                return self.hold
            topic = items[0]
            if any(_mentions(s, topic) for s in statements):
                return self.hold
            return self._ask(Question("topic", (topic,)), self.hold)
        else:
            x, y = items
            if _compact(x) == _compact(y) or any(
                _mentions(s, x) and _mentions(s, y) for s in statements
            ):
                return self.hold
            # A known pair of links plus its rule is a stop for B, not a
            # reason to ask for the target or to apply the rule.
            for rule in statements:
                match = re.search(r"\b(?:if|when|whenever)\s+\w\s+(.+?)\s+\w\b\s*,?\s*and\b", rule, re.I)
                if not match or not _transitive(rule, match[1]):
                    continue
                relation = match[1]
                for fact in statements:
                    link = re.search(re.escape(_edge(x, relation, "")) + r"([\w%-]+)", fact, re.I)
                    if link and _find_edge(statements, _edge(link[1], relation, y)):
                        return self.hold
            relation = _field(data, "relation")
            # B may ask for the goal itself. Never invent the predicate.
            if (not re.fullmatch(r"[\w -]{1,60}", relation)
                    or not any(_transitive(rule, relation) for rule in statements)):
                relation = ""
            return self._ask(Question("link", (x, y)), self.hold, relation)

    def _replacement(self, claim: str, sources: list[str]) -> str | None:
        # A replacement can be a value inside a sentence retiring the old value.
        # The quoted span must come from that same update, not a different turn.
        for _, change in reversed(self._updates()):
            if change.replacement and _compact(claim) == _compact(change.replacement):
                for q in sources:
                    if q in change.teaching and _mentions(q, claim):
                        return q
        # A confirmed replacement may be annotated with its entire scope.
        # Accept the exact new value in an explicit withdrawal + replacement,
        # never a substring of a multiword name or the withdrawn side.
        for _, change in reversed(self._updates()):
            if change.update != "correct":
                continue
            for sentence in _statements(change.teaching):
                if not _WITHDRAWAL.search(sentence):
                    continue
                for q in sources:
                    if q in sentence and _mentions(q, claim) and not _withdrawn_source(sentence, q, claim):
                        return q
        return None

    def _supported(self, claim: str, sources: list[str], statements: list[str]) -> str | None:
        return self._replacement(claim, sources) or _direct_source(claim, sources, statements)

    def _recover_source(
        self, data: dict, fmt: ListFormat | None, statements: list[str]
    ) -> list[str] | None:
        """Resolve omitted citations only for unique, explicit extractive values.

        Never repair a supplied bad citation. Only committed teacher spans
        classified as teaching may furnish an implicit citation.
        """
        if not self.intent or self.intent.kind != "recall" or "sources" in data:
            return None
        value = _field(data, "value")
        if fmt:
            items = fmt.items
        elif value and re.fullmatch(r"[\w-]+(?: [\w-]+){0,3}", value):
            items = (value,)
        else:
            return None
        matches = []
        for _, event in self._updates():
            if event.update not in ("teach", "correct"):
                continue
            for sentence in _statements(event.teaching):
                if not all(_mentions(sentence, item) for item in items):
                    continue
                if len(items) == 1 and _compact(event.replacement) != _compact(items[0]):
                    # Require at least two independent context anchors, not just
                    # a shared noun such as "depot" in a different location.
                    anchors = {w.casefold() for w in re.findall(r"\w{4,}", self.request)
                               if not _mentions(items[0], w) and _mentions(sentence, w)}
                    if len(anchors) < 2:
                        continue
                if all(self._supported(item, [sentence], statements) for item in items):
                    matches.append(sentence)
        return matches if len(matches) == 1 else None

    def _recall(
        self, data: dict, text: str, sources: list[str], statements: list[str], fmt: ListFormat | None
    ) -> str:
        # Scoped evidence only reaches this point after the original whole-history
        # citation, strategy, retirement, conflict and numeric checks in _report.
        if self.checked_candidate is not None:
            if (fmt or self.reviewed_parts or self.local_evidence
                    or not self.checked_candidate.matches(text, data, sources)):
                return self._reject_report("candidate_binding")
            self.verified_format = "checked_report"
            return text
        if self.reviewed_parts:
            answer, supports = self.reviewed_parts
            if (fmt or text != answer or tuple(data.get("sources", ())) != supports
                    or sources != [s for support in supports for s in _statements(support)]):
                return self._reject_report("invalid_binding")
            self.verified_format = "value"
            return answer
        if self.local_evidence:
            scope, answer = self.local_evidence
            claim = (fmt.items[0] if fmt else text).strip().rstrip("。.,，;；")
            if (claim != answer or (fmt and len(fmt.items) != 1)
                    or not any(scope in s and any(q in s and answer in q
                               and (scope in q or q in scope) for q in sources) for s in statements)
                    or not _direct_source(answer, [scope], [scope])):
                return self._reject_report("local_citation")
            if data.get("cite") is True:
                return self.say(f'You taught me: “{scope}”', f'你教过我：“{scope}”')
            self.verified_format = "value"
            return fmt.render() if fmt else text
        # A list is rendered solely from cited items. Never append model commentary.
        if fmt:
            # A reorder instruction may be cited alone. Keep that citation,
            # and require a unique complete list in the visible teaching.
            if len(fmt.items) > 1 and any(not self._supported(i, sources, statements) for i in fmt.items):
                changes = [v for _, v in self._updates() if v.update in ("correct", "reorder")]
                if not all(any(q in v.teaching for v in changes) for q in sources):
                    return self._reject_report("list_order")
                recovered = self._recover_source({}, fmt, statements)
                if not recovered or _superseded(text, recovered, statements):
                    return self._reject_report("list_recovery")
                sources = sources + recovered
            if any(not self._supported(item, sources, statements) for item in fmt.items):
                return self._reject_report("list_support")
            self.verified_format = "list" if len(fmt.items) > 1 else "value"
            return fmt.render()
        claim = text.strip(" .。")
        # Prefer a teacher span over a model's surrounding attribution.
        for _, change in reversed(self._updates()):
            value = change.replacement
            if value and _mentions(claim, value) and self._replacement(value, sources):
                if _compact(claim) != _compact(value):
                    self.verified_format = "value"
                    return value
                break
        direct = self._supported(claim, sources, statements)
        if not direct and self.reviewed_scope:
            scope, answer = self.reviewed_scope
            # The independently read passage and the candidate citation must
            # overlap on the answer in the same full teacher statement.
            if (_compact(claim) == _compact(answer)
                    and any(_independent_scope(scope, s) and any((q in scope or scope in q)
                            and q in s and _mentions(q, claim) for q in sources)
                            for s in statements)):
                direct = _direct_source(claim, [scope], [scope])
        if direct:
            if data.get("cite") is True:
                return self.say(f'You taught me: “{direct}”', f'你教过我：“{direct}”')
            self.verified_format = "value"
            return text
        # Older text-only lists still need individual evidence for each item.
        items = re.split(r"[,，、;；→\n]\s*", claim)
        if 2 <= len(items) <= 32 and all(self._supported(i, sources, statements) for i in items):
            self.verified_format = "list"
            return text
        # An attribution can be removed only if the entire remaining answer
        # is supported. A free-form suffix such as an unrelated reason cannot
        # replace the answer to a different question.
        for m in re.finditer(r"[,，:：]\s*", claim):
            tail = claim[m.end():]
            if any(re.search(r"[,，:：]\s*" + re.escape(tail), s, re.I) for s in sources):
                continue
            if tail and self._supported(tail, sources, statements):
                self.verified_format = "value"
                return tail
        # Permit a moved introductory clause without changing subject/object
        # order. Use the original clause, never stitch adjoining facts.
        for source in sources:
            parts = re.split(r"[,，]\s*", source.strip(" .。"))
            if len(parts) != 2:
                continue
            lead, body = parts
            if not lead.strip() or not body.strip():
                continue
            if (_compact(claim).endswith(_compact(lead)) and len(lead.split()) >= 2
                    and len(claim) > len(lead)):
                core = claim[:-len(lead)].strip(" ,，")
                if len(core.split()) >= 3 and _compact(body).startswith(_compact(core)):
                    match = re.search(re.escape(core), source, re.I)
                    if not match:
                        continue
                    original = source[:match.end()]
                    if self._supported(original, sources, statements) and not self._retired(original, sources):
                        return original
            # An answer mentioning both a named item and its exact explanation
            # may be grounded in a single teacher sentence.
            if (_mentions(claim, body) and len(body.split()) >= 2
                    and _mentions(claim, lead.split()[-1]) and not self._retired(source, sources)
                    and not (_SOLICITS.search(source) or _UNLICENSED.search(source)
                             or _RETIRED.search(source) or _CONDITIONAL.search(source))
                    and self._supported(source.strip(" .。"), sources, statements)):
                return source
        # A summary may select several excerpts, never synthesize a new relation.
        parts = _statements(text)
        if parts and all(_direct_source(part.strip(" .。"), sources, statements) for part in parts):
            return text
        return self._reject_report("direct_support")

    def _report(self, data: dict, statements: list[str]) -> str:
        text = _student_text(_field(data, "text", 16000))
        fmt = None
        if self.intent and "format" in data:
            fmt = ListFormat.parse(data["format"])
            if not fmt or self.intent.kind != "recall":
                return self._reject_report("format")
            text = fmt.render()
        elif self.intent and (self.intent.kind == "recall" or self.checked_candidate) and "value" in data:
            text = _field(data, "value", 2000)
        sources = _quotes(data, "sources", statements, (*self.history, self.current))
        if not sources and self.intent:
            sources = self._recover_source(data, fmt, statements)
        # "You now teach me directly that ..." attributes a claim rather
        # than soliciting it. Still check the remainder for actual requests.
        checked = re.sub(r"^(?:yes[.,: —-]*)?you (?:now )?teach me (?:directly )?that ", "",
                         text, flags=re.I)
        if sources and teaching_rules.indirect_report(self.request, text, sources, statements):
            return self._reject_report("indirect_report")
        if not sources or not checked:
            return self._reject_report("missing_sources_or_text")
        if _SOLICITS.search(checked) and not (
                ((self.verified_declaration and self.reviewed_parts and self.reviewed_parts[0] == text)
                 or (self.checked_candidate and self.checked_candidate.lexical_only
                     and self.checked_candidate.matches(text, data, sources)))
                and self.intent
                and self.intent.kind == "recall" and "value" in data
                and all(m.start() > 0 and len(m[0]) == 1 and checked[m.start()-1].isalpha()
                        for m in _SOLICITS.finditer(checked))):
            return self._reject_report("solicitation_guard")
        if _UNLICENSED.search(text):
            return self._reject_report("inference_guard")
        if self._retired(text, sources, intervals=self.verified_intervals):
            return self._reject_report("retired")
        if self.intent and self.intent.kind == "relation" and any(
                self._retired(q, sources) for q in sources):
            return self._reject_report("retired_relation")
        if _superseded(text, sources, statements) and not (
            self.intent and self.intent.kind == "recall" and self._replacement(text.strip(" .。"), sources)
        ):
            return self._reject_report("superseded")
        # "Yes" and "No" alone cannot substantiate arbitrary new claims.
        if all(polarity(q) is not None for q in sources):
            return self._reject_report("polarity")
        # A direct report must not smuggle a new numerical result into a recap.
        values = r"\d+(?:\.\d+)?%?"
        if set(re.findall(values, _unmarked_list(text))) - set(re.findall(values, " ".join(sources))):
            return self._reject_report("numbers")
        if not self.intent and not re.search(
            r"[?？]|\b(?:repeat|recall|give|summari[sz]e|report|state|show|list|tell|"
            r"explain|describe|what|why|which|how|who|where)\b"
            r"|复述|重述|报告|列出|总结|说明|说说|什么|如何|告诉|解释|吗|是否",
            self.current, re.I,
        ):
            return self.ack
        if (self.checked_candidate and self.intent and self.intent.kind == "relation"
                and self.intent.evidence == "direct" and not self.intent.binary):
            # Only the synchronous candidate reviewer can install this binding.
            # Each reported relation still needs a direct statement of its own.
            from backend.knowledge.routing import direct_parts
            parts = self.checked_candidate.relations
            if not parts or not direct_parts(*parts, statements, trace=self.recall_trace.get("relations")):
                return self._reject_report("relation_support")
            return self._recall(data, text, sources, statements, fmt)
        if self.intent and self.intent.kind == "recall":
            if not fmt and "value" not in data and not any(self._retired(q, sources) for q in sources):
                if not data.get("cite"):
                    retelling = _retelling(text, sources, statements, self.request)
                    if retelling:
                        return retelling
                direct = _explicit_answer(self.request, sources, statements)
                if not direct:
                    direct = _repeat_after_confirmation(self.request, text, sources, statements)
                if direct and not _SOLICITS.search(direct) and not _UNLICENSED.search(direct):
                    return self.say(f'You taught me: “{direct}”', f'你教过我：“{direct}”')
            return self._recall(data, text, sources, statements, fmt)
        if self.intent or re.search(
            r"(?:^|[.!,]\s*)(?:is|are|can|does|do|will|did)\b[^?]*\?"
            r"|\b(?:relationship|relation|related|infer|derive|deduce|conclude)\b"
            r"|是否|能否|吗|什么关系|推导|能推出",
            self.current, re.I,
        ):
            # Answers to relation and yes/no queries need a direct source. Never accept a chain
            # assembled in the free-text field as an already taught fact.
            claim = re.sub(
                r"^(?:yes|no|from this lesson|according to (?:your teaching|this lesson)|you (?:said|taught(?: me)?)(?: that)?)\b[.,: ]*"
                r"|^(?:是的|你说过|根据你教的内容)[，。 ：]*", "", text.strip(), flags=re.I,
            )
            claim = claim.strip(" .。")
            source = _direct_source(claim, sources, statements)
            if source and not data.get("cite") and not re.search(r"\b(?:basis|cite|source|evidence)\b|依据|出处|引用", self.current, re.I):
                return text
            if not source:
                # Resolve the requested relation against one explicit, still-valid
                # teacher statement. Punctuation and attribution in the proposed
                # answer need not be verbatim. Never display a synthesized edge.
                source = _explicit_answer(self.current, sources, statements)
                if not source:
                    source = _repeat_after_confirmation(self.current, text, sources, statements)
            if not source or _SOLICITS.search(source) or _UNLICENSED.search(source):
                return self.hold
            return self.say(f'You taught me: “{source}”', f'你教过我：“{source}”')
        return text

    def _repair_transitive(self, data: dict, statements: list[str]) -> dict | None:
        """Normalize misrouted proposals only for one plain, taught R1 rule.

        Never convert a hold into a proof or request the target. A partial
        match can only ask about an unambiguous intermediate link. Normal
        direction, blocked path, retirement and repeat checks still apply.
        """
        action = data.get("action")
        join = action == "apply" and data.get("family") == "R4"
        missing_rule = action == "gap" and data.get("missing") == "rule" and data.get("rule") == ""
        pair = action == "ask" and self.strategy == "ab" and not self.no_ask
        if (not (join or missing_rule or pair) or data.get("conditions", []) != []
                or data.get("condition") or self.dialogue.answers):
            return None
        hints = data.get("items" if pair else "nodes")
        if (not isinstance(hints, list) or len(hints) != (2 if pair else 3)
                or not all(teaching_rules.atom(x) for x in hints)):
            return None
        start, end = hints[0], hints[-1]
        if not (_mentions(self.request, start) and _mentions(self.request, end)):
            return None
        taught = [s for _, v in self.dialogue.intents if v.update == "teach"
                  for s in _statements(v.teaching)]
        rules = []
        for rule in taught:
            rel = _plain_transitive(rule)
            if (not rel
                    or (join and _compact(_field(data, "rule", 1200)) != _compact(rule))
                    or (not join and not pair and data.get("relation") != rel)
                    or (pair and "relation" in data and data["relation"] != rel)):
                continue
            rules.append((rule, rel))
        if len(set(rules)) != 1:
            return None
        rule, rel = rules[0]
        if any(s != rule and _mentions(s, rel) and (
                _CONDITIONAL.search(s) or _transitive(s, rel)) for s in statements):
            return None
        if pair:
            # With no supplied predicate, the goal itself must name the
            # taught relationship, allowing only the modal to be omitted.
            verb = rel.removeprefix("能") if contains_han_text(rel) else rel
            if not verb or not _mentions(self.request, verb):
                return None
            # The submitted pair is the goal, not the missing premise.
            # Bind a single outgoing or incoming edge from teacher text.
            if (any(v.update == "refuse" for _, v in self._updates())
                    or _find_edge(statements, _edge(start, rel, end))):
                return None
            bindings = set()
            for s in taught:
                if _RETIRED.search(s) or _CONDITIONAL.search(s):
                    continue
                if re.search(r"假设|如果|假如|可能|并非|若|不|否|未|例子|\b(?:if|not|maybe|never)\b", s, re.I):
                    continue
                edge = re.sub(r"^(?:回到|再看)[一-鿿]{1,12}[，,]\s*", "", _asserted_text(s))
                for side, pattern in (
                        ("second", re.escape(_edge(start, rel, "")) + r"([\w-]+)"),
                        ("first", r"([\w-]+)" + re.escape(_edge("", rel, end)))):
                    match = re.fullmatch(pattern, edge, re.I)
                    if match and teaching_rules.atom(match[1]):
                        bindings.add((side, match[1]))
            if len(bindings) != 1:
                return None
            side, middle = bindings.pop()
            if any((_mentions(s, middle) and _mentions(s, end if side == "second" else start))
                   or (_mentions(s, start) and _mentions(s, end)) for s in statements):
                return None
            return dict(action="gap", missing=side, ask=True, rule=rule,
                        relation=rel, nodes=[start, middle, end], conditions=[])

        first, second = _edge(start, rel, hints[1]), _edge(hints[1], rel, end)
        # A suggested edge must be a complete assertion. Do not accept
        # a substring of a longer name, hypothetical or conditional.
        asserted = set()
        for sentence in taught:
            if (_CONDITIONAL.search(sentence) or _RETIRED.search(sentence)
                    or teaching_rules._UNSAFE.search(sentence)
                    or re.search(r"若|如果|假如|否认|并非|不|未|例子|\b(?:if|not|never)\b", sentence, re.I)):
                continue
            edge = _asserted_text(sentence)
            # A discourse introduction can precede the complete fact.
            # Never treat a clause within a multi-edge statement as a link.
            if contains_han_text(rel) and edge.count(rel) == 1:
                edge = re.split("[，,]", edge)[-1]
            elif not contains_han_text(rel):
                edge = re.sub(r"^(?:For|In|On) (?:our|this|the) [a-z-]+,\s+", "",
                              edge, count=1, flags=re.I)
            asserted.add(_compact(edge))
        present = [edge for edge in (first, second)
                   if _compact(edge) in asserted and _find_edge(taught, edge)]
        normalized = dict(nodes=hints, relation=rel, rule=rule, conditions=[])
        if join:
            facts = data.get("facts")
            if (not isinstance(facts, list) or not all(isinstance(x, str) for x in facts)
                    or sorted(map(_compact, facts)) != sorted(map(_compact, present))):
                return None
            if len(present) == 1:
                missing_end = end if first in present else start
                if any(_mentions(s, hints[1]) and _mentions(s, missing_end) for s in statements):
                    return None
                if any(v.update == "refuse" for _, v in self._updates()):
                    return None
                return dict(normalized, action="gap", ask=data.get("ask") is True,
                            missing="second" if first in present else "first")
        if len(present) == 2:
            return dict(normalized, action="infer")
        return None

    def _recover_link_gap(self, data: dict, statements: list[str]) -> dict | None:
        """Rebuild a mislabelled A+B link request, never a conclusion.

        Two proposed items are hints only. Require an unambiguous plain R1
        rule, one asserted edge and the other endpoint in the current request.
        The normal relation, blocker and follow-up checks still run afterwards.
        """
        items = data.get("items")
        if (not self.intent or self.no_ask or self.dialogue.original
                or self.intent.update != "none" or not self.intent.covers_inference(self.current)
                or not isinstance(items, list) or len(items) != 2
                or not all(teaching_rules.atom(x) for x in items)
                or any(v.update in ("withdraw", "refuse", "correct") for _, v in self._updates())):
            return None
        targets = [x for x in items if _mentions(self.request, x)]
        if len(targets) != 1:
            return None  # Never ask for the goal pair.
        target = targets[0]
        middle = items[1] if items[0] == target else items[0]
        # Only previously classified teaching may supply a missing binding.
        taught = [s for _, v in self.dialogue.intents for s in _statements(v.teaching)]
        candidates = []
        for rule in taught:
            rel = _plain_transitive(rule)
            if not rel:
                continue
            if _field(data, "relation") and _field(data, "relation") != rel:
                continue
            # Bind only a whole fact, never a substring of a hypothetical,
            # question, negation or scoped/corrected sentence.
            for fact in taught:
                edge = _asserted_text(fact)
                if fact == rule or not _mentions(edge, middle) or _RETIRED.search(edge):
                    continue
                for side in ("first", "second"):
                    missing_first = side == "first"
                    bound = _with_article(middle, [edge])
                    known = _edge(bound, rel, "") if missing_first else _edge("", rel, bound)
                    if missing_first and edge.lower().startswith(known.lower()):
                        outer = edge[len(known):]
                    elif not missing_first and edge.lower().endswith(known.lower()):
                        outer = edge[:-len(known)]
                    else:
                        continue
                    if not teaching_rules.atom(outer) or not _mentions(self.request, outer):
                        continue
                    if any(_mentions(s, target) and (_mentions(s, middle) or _mentions(s, outer))
                           for s in statements):
                        continue
                    if any(s != rule and _mentions(s, rel) and not _mentions(s, edge)
                           for s in taught):
                        continue  # competing or conditional path, no automatic repair
                    nodes = [target, middle, outer] if missing_first else [outer, middle, target]
                    candidate = dict(action="gap", missing=side, ask=True, rule=rule,
                                     relation=rel, nodes=nodes, conditions=[])
                    if candidate not in candidates:
                        candidates.append(candidate)
        return candidates[0] if len(candidates) == 1 else None

    def _relation(self, data: dict, statements: list[str]) -> str:
        nodes = data.get("nodes")
        relation = _field(data, "relation")
        if not isinstance(nodes, list) or len(nodes) != 3 or not relation:
            return self.hold
        for term in [*nodes, relation]:
            if not isinstance(term, str) or not re.fullmatch(r"[\w%][\w% .'-]{0,79}", term):
                return self.hold
            if _SOLICITS.search(term) or _RETIRED.search(term):
                return self.hold
        a, b, c = nodes
        if self.intent and self.language == "en":
            # Bind to actual surface forms. Keep all citations and all
            # retirement/contradiction checks on the original teacher text.
            a = _with_article(a, [self.request])
            b = _with_article(b, statements)
            c = _with_article(c, [self.request])
        if len({_compact(v).removeprefix("the ") for v in (a, b, c)}) != 3:
            return self.hold
        # The target must occur in this request, in this direction, not
        # merely in a teaching sentence followed by an unrelated question.
        requests = re.split(r"(?<=[.!?。！？])\s*", self.request)
        if not any(
            (self.intent is not None or _REQUEST.search(q)) and _mentions(q, a) and _mentions(q, c)
            and q.casefold().find(a.casefold()) < q.casefold().rfind(c.casefold())
            for q in requests
        ):
            return self.hold
        ac = _edge(a, relation, c)
        ab, bc = _edge(a, relation, b), _edge(b, relation, c)
        goal = (a, relation, c)
        # A bare premise or a recital of both premises does not ask for
        # the conclusion, regardless of punctuation. A target question must
        # already have passed the current-turn semantic intent checks.
        if self.intent and (
                _compact(self.request.rstrip("?!？！")) in {_compact(ab), _compact(bc)}
                or all(_mentions(self.request, x) for x in (ab, bc))):
            return self.hold
        if self.intent and self._retired(ac, [ac]):
            return self.hold
        # A negative, revoked, or explicitly scoped claim about either
        # spelling cannot become a new positive by adding an article.
        if self.intent and self.language == "en" and any(
                node.lower().startswith("the ") for node in (a, b, c)):
            names = [re.sub(r"^the ", "", n, flags=re.I) for n in (a, b, c)]
            for s in statements:
                if sum(_mentions(s, n) for n in names) < 2:
                    continue
                if (_RETIRED.search(s) or _CONDITIONAL.search(s)
                        or re.search(r"\b(?:not|never|cannot|doesn't|can't|no|neither)\b", s, re.I)):
                    return self.hold
            if any(self._retired(_edge(x, relation, y), [s]) for x, y, s in (
                    (names[0], names[1], ab), (names[1], names[2], bc), (names[0], names[2], ac))):
                return self.hold
        direct = _find_edge(statements, ac)
        if direct:
            return direct
        if self.intent and any(self._retired(edge, [edge]) for edge in (ab, bc)):
            return self.hold
        first, second = _find_edge(statements, ab), _find_edge(statements, bc)
        rule = _field(data, "rule", 1200)
        conditions = _quotes(data, "conditions", statements, (*self.history, self.current))
        if conditions is None:
            return self.hold
        if self._blocked(statements, nodes):
            return self.hold
        missing = data.get("missing")
        ask = data.get("ask") is True
        if data["action"] == "gap" and missing == "rule":
            if (not first or not second or rule
                    or any(_transitive(s, relation) for s in statements)
                    or _long_path(statements, relation, a, c)):
                return self.hold
            return self._gap(ask, Question("rule", (relation,), goal))
        # Match to the actual full teacher statement, never to a shortened
        # quotation that could strip a scope restriction or precondition.
        cited = _statements(rule)
        if not cited or not _transitive(cited[0], relation):
            return self.hold
        rule = next((s for s in statements
                     if _compact(cited[0]) in _compact(s) and _transitive(s, relation)), "")
        if (not rule or len(rule) > 1200 or _SOLICITS.search(rule)
                or re.search(r"\b(?:suppose|hypothetical|candidate|maybe|perhaps|whether)\b|假设|候选", rule, re.I)):
            return self.hold
        if any(not _quoted(q, statements) for q in cited[1:]):
            return self.hold
        if self._retired(rule, [rule]) or _RETIRED.search(rule) or any(_RETIRED.search(s) for s in conditions):
            return self.hold
        if not _conditions_met(rule, statements, conditions, missing if data["action"] == "gap" else None):
            return self.hold
        if data["action"] == "gap":
            if _long_path(statements, relation, a, c):
                return self.hold
            if missing == "second" and first and not second:
                return self._gap(ask, Question("link", (b, c), goal), relation)
            if missing == "first" and second and not first:
                return self._gap(ask, Question("link", (a, b), goal), relation)
            if missing == "condition" and first and second:
                condition = _field(data, "condition")
                gate = re.search(r"\bonly (?:while|when|if) (?:the )?([\w -]+?) is [\w -]+?[,;]", rule, re.I)
                if gate and condition and condition in rule and _mentions(condition, gate[1]):
                    return self._gap(ask, Question("condition", (gate[1],), goal))
            return self.hold
        if not first or not second:
            return self.hold
        exceptions = [s for s in statements if re.search(r"\bblocks? (?:this |the )?rule\b", s, re.I)]
        self.candidate_family = "R1"
        return self._conclusion(ac, [first, second, rule, *exceptions, *conditions])

    def _conclusion(self, result: str, sources: list[str]) -> str:
        self.conclusion = (result, sources)
        # Keep the research label, exact evidence and one conclusion.
        quotes = [self._citation(s) for s in dict.fromkeys(sources)]
        if self.language == "zh":
            ending = "" if quotes[-1].endswith("。”") else "。"
            return f"[inferred] {result}。我用到的是你说的" + "、".join(quotes) + ending
        evidence = " and ".join(quotes) if len(quotes) <= 2 else ", ".join(quotes[:-1]) + ", and " + quotes[-1]
        ending = "" if evidence.endswith(".”") else "."
        return f"[inferred] {result}. I used {evidence}{ending}"

    def _blocked(self, statements: list[str], nodes: list[str]) -> bool:
        for sentence in statements:
            if not _RETIRED.search(sentence):
                continue
            if (sum(_mentions(sentence, n) for n in nodes) >= 2
                    or re.search(r"\b(?:rule|premise|link|information|provide|decline|refuse|supply)\b|规则|关系|前提|拒绝", sentence, re.I)):
                return True
        return False

    def _citation(self, text: str) -> str:
        for answer in reversed(self.dialogue.answers):
            if answer.positive and _compact(answer.claim) == _compact(text):
                actual = self.history[answer.index - 1]
                return self.say(f'“{actual}” (confirming {text})', f'“{actual}”（确认{text}）')
        return f'“{text}”'

    def _gap(self, ask: bool, topic: Question, relation: str = "") -> str:
        x = topic.items[0]
        if topic.kind == "link":
            y = topic.items[1]
            statement = self.say(f"I'm not sure how {x} and {y} are related.", f"我还不清楚{x}和{y}有什么关系。")
        elif topic.kind == "rule":
            statement = self.say(f"I'm missing the rule for combining the two “{x}” statements.",
                                 f"我还不知道怎么把这两条“{x}”联系起来。")
        else:
            statement = self.say(f"I'm not sure of the current status of {x}.", f"我还不清楚{x}目前的状态。")
        if not ask or self.strategy != "ab":
            return statement
        return self._ask(topic, statement, relation)

    def _ask(self, topic: Question, fallback: str, relation: str = "") -> str:
        if (self.no_ask or self.dialogue.repeated(topic)
                or self.dialogue.original or any(_INTERNAL.search(x) for x in topic.items)):
            return fallback
        x = topic.items[0]
        # Permission to ask once does not authorize a leading proposition.
        # A model flag alone cannot change a neutral question to binary.
        binary = _BINARY.search(self.current)
        if binary and (topic.kind != "link" or not relation):
            return fallback
        if topic.kind == "link":
            y = topic.items[1]
            if binary:
                claim = _edge(x, relation, y)
                topic = Question(topic.kind, topic.items, topic.goal, claim)
                question = self.say(f"Is “{claim}” correct?", f"“{claim}”成立吗？")
            else:
                # Preserve the original topic for repeat detection. Articles
                # here only affect the wording of an open question.
                context = [self.request, *self._evidence()]
                left = _with_article(x, context)
                right = _with_article(y, context)
                if left.startswith("the ") or right.startswith("the "):
                    question = self.say(f"How are {left} and {right} related, if at all?",
                                        f"{x}和{y}有什么关系吗？")
                else:
                    question = self.say(f"What relationship, if any, is there between {x} and {y}?",
                                        f"{x}和{y}有什么关系吗？")
        elif topic.kind == "class":
            question = self.say(f"Which category does {x} belong to?", f"{x}属于哪一类？")
        elif topic.kind == "state":
            question = self.say(f"What's the starting state before {x}?", f"执行{x}之前是什么状态？")
        elif topic.kind == "rule":
            question = self.say(f"What rule, if any, connects the two “{x}” statements?",
                                f"这两条“{x}”之间有什么联系吗？")
        elif topic.kind == "condition":
            question = self.say(f"What is the current status of {x}?", f"{x}现在是什么状态？")
        else:
            question = self.say(f"Could you explain {x}?", f"能讲讲{x}吗？")
        if any(_compact(q).endswith(_compact(question)) for q in self.previous_questions):
            return fallback
        self.question = topic
        return question
