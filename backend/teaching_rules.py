"""One-step proofs for ordinary API teaching.

The proposal selects spans and bindings. Only teacher statements can supply
premises. No model answer, code, expression or earlier proof is evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Proof:
    result: str
    sources: tuple[str, ...]
    # Nonempty only when exactly one input slot remains unbound.
    gap: str = ""
    focus: str = ""


def clean(s: str) -> str:
    return s.strip(" \t\r\n.。！!")


def key(s: str) -> str:
    return clean(s).casefold()


def has(text: str, name: str) -> bool:
    if not name:
        return False
    if re.search("[一-鿿]", name):
        return name in text
    return bool(re.search(r"(?<![a-z0-9_-])" + re.escape(name) + r"(?![a-z0-9_-])", text, re.I))


def atom(obj: object) -> str:
    if isinstance(obj, str) and re.fullmatch(r"[\w-]+(?: [\w-]+){0,5}", obj) and len(obj) <= 64:
        return obj
    return ""


# These are rejection guards, never positive evidence for a conclusion.
_UNSAFE = re.compile(
    r"[=+*/<>^%?？]|\[inferred\]|\b(?:maybe|might|some|most|usually|except|unless|"
    r"assuming|suppose|perhaps|times|divided by|plus|minus|average of|only if|or)\b|"
    r"可能|大部分|通常|多数|有些|除非|仅当|例外|假设|或者|乘以|除以|加上|减去|平方", re.I)
_MULTI = re.compile(
    r"\b(?:twice|thrice|repeatedly|again and again|(?:two|three|four|five|\d+) times|"
    r"then (?:do|apply|run|execute))\b|连续|反复|多次|[两二三四五六七八九十百\d]+\s*(?:次|下|遍|回)|"
    r"先.+再|然后|[+*/=^]|计算|代入|求解|\b(?:calculate|evaluate|substitute)\b", re.I)
_INVALID = re.compile(
    r"撤[销回]|作废|失效|收回|划掉|不再|不成立|更正|改为|改成|\b(?:withdraw\w*|retract\w*|"
    r"revok\w*|invalid\w*|no longer|correction|replace)\b", re.I)


@dataclass(frozen=True)
class ApplicationLimit:
    reason: str
    spans: tuple[tuple[int, int], ...]

    @property
    def allowed(self):
        return self.reason in ("unspecified", "once")


# Scan complete expressions, never a suffix of a number. Do not rewrite sources.
_COUNT = re.compile(
    r"(?P<number>[零〇一两二三四五六七八九十百千万\d]+(?:[.．点][\d零一二三四五六七八九]+)?)"
    r"\s*(?:次|下|遍|回|步)|\b(?P<english>once|twice|thrice|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+(?:\.\d+)?)\s+"
    r"(?:times?|steps?|applications?))\b", re.I)
_CHAIN = re.compile(r"连续|反复|多次|先.+再|然后|[+*/=^]|计算|代入|求解|"
                    r"\b(?:repeatedly|again and again|then (?:do|apply|run|execute)|"
                    r"calculate|evaluate|substitute)\b", re.I)


def application_limit(current: str, verified_lesson: str = "") -> ApplicationLimit:
    """Negative guard only. Permission still needs complete intent and strategy checks."""
    text = current
    if verified_lesson and current.count(verified_lesson) == 1:
        text = current.replace(verified_lesson, " " * len(verified_lesson), 1)
    match = _CHAIN.search(text)
    if match:
        return ApplicationLimit("chain_or_calculation", (match.span(),))
    spans = []
    for m in _COUNT.finditer(text):
        n = m["number"]
        if n:
            # Exclude a labelled ordinal and avoid treating the tail of a
            # decimal, negative or range as the count one.
            prefix = text[:m.start()].rstrip()
            if prefix.endswith("第") or (m[0] == "一下" and prefix.endswith(
                    ("问", "解释", "看", "确认", "说明", "判断", "检查"))):
                continue
            once = n in ("一", "1", "１") and not prefix.endswith(("-", "−", "~", "至", "到"))
        else:
            once = m["english"].lower().split()[0] in ("once", "one", "1", "１")
        spans.append(m.span())
        if not once:
            return ApplicationLimit("invalid_count", tuple(spans))
    if len(spans) > 1:
        return ApplicationLimit("multiple_counts", tuple(spans))
    return ApplicationLimit("once" if spans else "unspecified", tuple(spans))


def _about(query: str, predicate: str) -> bool:
    """Require an outcome anchor, not just an input noun in the request."""
    words = re.findall(r"[a-z][a-z0-9_-]*|[一-鿿]+", predicate.casefold())
    for word in words:
        if re.search("[一-鿿]", word):
            if any(word[i:i+2] in query for i in range(len(word)-1)):
                return True
        elif word not in {"a", "an", "in", "is", "are", "be", "the", "must", "not", "can",
                          "cannot", "has", "have", "to", "will", "of", "it", "for", "with"}:
            if has(query, word) or (word.endswith("s") and has(query, word[:-1])):
                return True
    return False


def _conditional(rule: str, facts: tuple[str, ...], q: str) -> Proof | None:
    # Literal antecedents only. No variables, converse or nested implications.
    match = re.fullmatch(r"(?:若|如果|当)(.+?)[，,]\s*(?:那么|则|就)?(.+)", rule)
    if not match:
        match = re.fullmatch(r"if (.+?),? then (.+)", rule, re.I)
    if not match:
        return None
    before, after = match.groups()
    required = re.split(r"且|并且| and |[，,]\s*", before, flags=re.I)
    if not 1 <= len(required) <= 2 or len(required) != len(facts):
        return None
    if sorted(map(key, required)) != sorted(map(key, facts)):
        return None
    if re.search(r"[,，;；]|如果|若|且|\b(?:and|then|if)\b", after, re.I):
        return None
    if not _about(q, after) or any(key(after) == key(f) for f in facts):
        return None
    return Proof(after, (*facts, rule))


def _category(rule: str, facts: tuple[str, ...], q: str, data: dict) -> Proof | None:
    subject, category = atom(data.get("subject")), atom(data.get("category"))
    if not subject or not category or not has(q, subject) or key(subject) == key(category):
        return None
    cat = re.escape(category)
    # Bind the full class name on both sides. A partial suffix ("keys" in
    # "foreign keys") must never satisfy a membership premise.
    zh = re.fullmatch(rf"(?:所有的?|每个|凡是)?\s*{cat}\s*(?:都|均)?((?:不能|必须|需要|要|可以|拥有|具有|有|是|会).+)", rule)
    en = re.fullmatch(rf"(?:all|every|each) {cat}s? (.+)", rule, re.I)
    if not (zh or en):
        return None
    prop = (zh or en)[1]
    if re.search(r"[，,;；]|且|如果|只有|\b(?:and|if|when)\b", prop, re.I) or not _about(q, prop):
        return None
    if zh:
        member = rf"{re.escape(subject)}\s*(?:是|属于)\s*(?:一[个门种])?{cat}"
        claim = subject + prop
    else:
        member = rf"{re.escape(subject)} is (?:an? )?{cat}"
        prop = re.sub(r"^are\b", "is", prop, flags=re.I)
        prop = re.sub(r"^have\b", "has", prop, flags=re.I)
        claim = subject + " " + prop
    if not facts:
        return Proof("", (rule,), "class", subject)
    if len(facts) == 1 and re.fullmatch(member, facts[0], re.I):
        return Proof(claim, (*facts, rule))
    return None


def _join(rule: str, facts: tuple[str, ...], q: str, data: dict) -> Proof | None:
    """Match two explicitly taught binary predicates, with one shared variable."""
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != 3 or not all(map(atom, nodes)):
        return None
    x, y, z = nodes
    if len(set(map(key, nodes))) != 3 or not has(q, x) or not has(q, z):
        return None
    # Full template matching preserves the direction of each relation,
    # including e.g. "若甲选修乙且乙由丙授课，则丙是甲的任课老师".
    m = re.fullmatch(r"(?:若|如果)(.+?)(?:且|，并且|，)(.+?)[，,](?:则|那么)(.+)", rule)
    if not m:
        m = re.fullmatch(r"if (.+?) and (.+?),? then (.+)", rule, re.I)
    if not m:
        # Role composition in ordinary Chinese. The second predicate and
        # target role must both be stated in the rule, never supplied by us.
        role = re.fullmatch(
            r"(?:如果|若)?一个(\w+?)(\w+?)了某(?:门|个|本)(\w+?)，(?:那么|则)?"
            r"这(?:门|个|本)\3的(\w+?)就是(?:他|她|该\1)的(\w+)", rule)
        if not role or len(facts) != 2:
            return None
        # Recover the exact verb from the actual first fact. Its complete
        # suffix must also occur before the rule's quantified middle object.
        first = next((f for f in facts if f.startswith(x) and f.endswith("了"+y)), "")
        if not first:
            return None
        verb = first[len(x):-len(y)-1]
        if len(verb) < 2 or not (role[1]+role[2]).endswith(verb):
            return None
        second = next(f for f in facts if f != first) if len(set(facts)) == 2 else ""
        name = role[4]
        exact = second in (y+"的"+name+"是"+z, z+"是"+y+"的"+name)
        passive = re.fullmatch(re.escape(y)+"由"+re.escape(z)+r"(\w{2,})", second)
        if not (exact or (passive and name.startswith(passive[1]))) or not has(q, role[5]):
            return None
        return Proof(z+"是"+x+"的"+role[5], (*facts, rule))
    for variables in ("甲乙丙", "XYZ"):
        a, b, c = variables
        slots = re.compile("[甲乙丙]" if a == "甲" else r"\b[XYZ]\b")
        patterns = m.groups()
        if not all(sorted(slots.findall(p)) == sorted(pair)
                   for p, pair in zip(patterns, (a+b, b+c, a+c))):
            continue
        predicates = [clean(slots.sub("", p)) for p in patterns]
        if (not all(predicates) or len(set(map(key, predicates))) == 1
                or not _about(q, predicates[2])
                or any(re.search(r"[,，;；]|且|或|\b(?:and|if|then)\b", p, re.I) for p in predicates)):
            return None
        bind = dict(zip(variables, nodes))
        f1, f2, goal = [slots.sub(lambda s: bind[s.group()], p) for p in patterns]
        if sorted(map(key, facts)) == sorted(map(key, (f1, f2))):
            return Proof(goal, (*facts, rule))
        if len(facts) == 1 and key(facts[0]) in (key(f1), key(f2)):
            # Ask about the other edge, never the requested pair.
            return Proof("", (*facts, rule), "edge", z if key(facts[0]) == key(f1) else x)
    return None


def _sequence(statement: str) -> list[str]:
    """Read a complete ordered state. Do not trust a model-proposed list."""
    statement = re.sub(r"^(?:容器|栈|队列)(?:开始|起初)是空的[，,]\s*", "", statement)
    match = re.fullmatch(
        r"(?:(?:当前|初始|现在的?)?(?:列表|顺序|栈|队列|序列)(?:里|中)?(?:依次)?(?:为|是|[:：])|"
        r"(?:我)?(?:往|向)?(?:一个)?(?:空)?(?:栈|队列)?(?:里|中)?(?:依次|按顺序|先)(?:放入|压入|加入|放|压)(?:了)?|"
        r"(?:the )?(?:list|sequence|stack|queue|order)(?: is|:)|I (?:pushed|added|inserted|put in))\s*(.+)",
        statement, re.I)
    if not match:
        return []
    body = re.sub(r"(?: in (?:that )?order|按此顺序)$", "", match[1], flags=re.I)
    items = re.split(r"(?:[、,，→]|\s+and\s+)\s*(?:and |then |(?:再|最后)(?:放入|放|压入|压)(?:了)?)?",
                     body, flags=re.I)
    items = [s.strip() for s in items]
    return items if 2 <= len(items) <= 32 and all(map(atom, items)) else []


_SCOPE = re.compile(r"^(?:咱们?|我们)?这(?:道)?题(?:里)?的?\s*")


def _operation(rule: str, facts: tuple[str, ...], q: str, data: dict) -> Proof | None:
    op = atom(data.get("operation"))
    if len(facts) == 2 and re.fullmatch(
            r"(?:It|The (?:container|stack|queue)) (?:started|was initially) empty", facts[0], re.I):
        # An empty baseline adds no items. Both quoted sentences still
        # have to be adjacent, verified teacher statements (checked in prove).
        state = facts[1]
    elif len(facts) <= 1:
        state = facts[0] if facts else ""
    else:
        return None
    if not op or not has(q, op) or not has(rule, op):
        return None
    name = re.escape(op)
    if len(re.findall(name, q, re.I)) != 1 or re.search(
            r"(?:什么是|定义|什么意思|怎么定义)|\b(?:define|definition|meaning|mean)\b", q, re.I):
        return None
    m = re.fullmatch(rf"{name}\s*(?:(?:操作)?(?:就是|是指|的意思是|表示|会|是|要|指的是)|means |will )?\s*(.+)",
                     _SCOPE.sub("", rule), re.I)
    if not m:
        return None
    instruction = m[1]
    end = re.fullmatch(
        r"(?:取出|拿走|移除|拿出)(?:栈中|队列中)?(最先|最早|最后|第一个|最后一个)"
        r"(?:放入|放进去|放进来|压入|加入|进入|入队|进来|入栈)"
        r"(?:且(?:尚未|还没)(?:离开|移除|被取出))?的(?:那个|元素|物品|对象)?|"
        r"(?:take|return|remove|select)s? (?:the )?(first|last)(?: (?:item|element|value))?(?: (?:inserted|added|pushed|put in))?", instruction, re.I)
    swap = re.fullmatch(
        r"交换(?:列表中?)?(?:首尾|第一个(?:元素)?和最后一个(?:元素)?)(?:元素)?(?:的位置)?(?:，中间(?:元素)?(?:保持)?不变)?|"
        r"swaps? (?:the )?first and last (?:items|elements)", instruction, re.I)
    toggle = re.fullmatch(
        r"(?:把|将)\s*(\w+)\s*变成\s*(\w+?)(?:，(?:把|将)\s*\2\s*变成\s*\1|，反之亦然)|"
        r"changes? (\w+) to (\w+) and (?:vice versa|\4 to \3)", instruction, re.I)
    if not any((end, swap, toggle)):
        return None
    if not facts:
        return Proof("", (rule,), "state", op)
    if toggle:
        if len(facts) != 1:
            return None
        left, right = toggle.groups()[:2] if toggle[1] else toggle.groups()[2:]
        initial = re.fullmatch(r"(?:当前|现在|目前|初始)?(?:状态|[a-zA-Z_]\w*?)\s*(?:为|是| is |[:：])\s*(\w+)", state, re.I)
        if not initial or key(initial[1]) not in (key(left), key(right)):
            return None
        result = right if key(initial[1]) == key(left) else left
    else:
        items = _sequence(state)
        if not items:
            return None
        if swap:
            items[0], items[-1] = items[-1], items[0]
            result = ("、" if re.search("[一-鿿]", q) else ", ").join(items)
        else:
            side = (end[1] or end[2]).casefold()
            result = items[-1] if side in ("最后", "最后一个", "last") else items[0]
    return Proof(result, (*facts, rule))


def _parts(sent: str, *, join: bool = False) -> list[str]:
    """Only expose complete facts or whole independent clauses."""
    whole = clean(sent)
    # A topic marker preceding the *entire* conditional is not a
    # premise. Never expose fragments inside that conditional.
    intro = re.fullmatch(r"(?:再看|来看|回到|换到)[一-鿿]{1,16}[，,]\s*((?:若|如果).+)", whole)
    if join and intro and not re.search(r"不|未|假|只有|除非|条件|否|例外", whole[:intro.start(1)]):
        return [whole, intro[1]]
    if re.search(r"若|如果|假如|\bif\b|未必|并非|不是|\bnot\b", whole, re.I):
        return [whole]
    parts = [whole]
    if not re.search(r"只有|除非|否定|并不|如果|除了|(?:^|[，,])当|\b(?:when|provided|unless|except)\b", whole, re.I):
        parts.extend(clean(s) for s in re.split(r"[，,;；]", whole))
    return [*parts, *(_SCOPE.sub("", s) for s in parts)]


def prove(data: dict, request: str, statements: list[str], *,
          limit: ApplicationLimit | None = None) -> Proof | None:
    family = data.get("family")
    rule, facts = data.get("rule"), data.get("facts")
    if (not isinstance(rule, str) or not clean(rule) or len(rule) > 400
            or not isinstance(facts, list) or len(facts) > 2
            or any(not isinstance(v, str) or not clean(v) or len(v) > 300 for v in facts)
            or (not limit.allowed if limit is not None else _MULTI.search(request))):
        return None
    rule = clean(rule)
    if family == "R4":
        rule = next((part for part in _parts(rule, join=True) if part.startswith(("若", "如果"))), rule)
    facts = tuple(map(clean, facts))
    if len(set(map(key, facts))) != len(facts):
        return None
    if family == "R5":
        if len(facts) == 1:
            facts = tuple(map(clean, re.split(r"(?<=\.)\s+", facts[0])))
        if len(facts) > 1 and (len(facts) != 2 or not any(
                (clean(a), clean(b)) == facts for a, b in zip(statements, statements[1:]))):
            return None
    if any(_UNSAFE.search(s) or _INVALID.search(s) for s in (rule, *facts)):
        return None
    for s in (rule, *facts):
        if not any(s in t and s in _parts(t, join=family == "R4" and s == rule)
                   and not _UNSAFE.search(t) and not _INVALID.search(t)
                   for t in statements):
            return None
    if family not in ("R2", "R3", "R4", "R5"):
        return None
    if family == "R2":
        proof = _conditional(rule, facts, request)
    elif family == "R3":
        proof = _category(rule, facts, request, data)
    elif family == "R4":
        proof = _join(rule, facts, request, data)
    else:
        proof = _operation(rule, facts, request, data)
    if not proof:
        return None
    for statement in statements:
        if _INVALID.search(statement):
            if (any(t in statement for t in (*proof.sources, proof.result) if t)
                    or "规则" in statement or re.search(r"\b(?:rule|premise)\b", statement, re.I)):
                return None
        # An incompatible second rule or a negative premise is not a
        # licence for the extractor to choose whichever answer it prefers.
        if family == "R2" and rule not in statement:
            if any(re.match(r"^(若|如果|当|if )" + re.escape(f) + r"[,， ]", statement, re.I)
                   for f in facts):
                return None
        if family == "R3" and rule not in statement and has(statement, data["category"]):
            if re.match(r"^(所有|每个|凡是|all |every |each )", statement, re.I):
                return None
        positive = re.sub(r"没有|并非|并不|不是|不|未|\b(?:not|never) ",
                          lambda m: "是" if m[0] == "不是" else "", statement, flags=re.I)
        if positive != statement and any(key(positive) == key(s) for s in (*facts, proof.result)):
            return None
        # Recheck the gap against ALL teacher statements. Omitting an input
        # from the proposal may not create a new permission to ask.
        if proof.gap == "class" and has(statement, proof.focus):
            return None
        if proof.gap == "edge" and has(statement, proof.focus) and has(statement, data["nodes"][1]):
            return None
        if family == "R5":
            if any(_sequence(t) and t not in facts for t in _parts(statement)):
                return None
            if proof.gap and re.search(r"状态|\bstate\b|\bflag\b", statement, re.I) and rule not in statement:
                return None
            if has(statement, data["operation"]) and rule not in statement:
                return None
    return proof


def indirect_report(request: str, text: str, sources: list[str], statements: list[str]) -> bool:
    """A list member or the consequent of a condition is not a taught result."""
    claim = key(text)
    if not claim:
        return False
    # Literal restatement of a complete teaching remains available to B.
    if any(key(s) == claim for s in statements if any(q in s for q in sources)):
        return False
    for sentence in statements:
        if not any(q in sentence for q in sources):
            continue
        if re.match(r"^(若|如果|当|if )", sentence, re.I):
            sides = re.split(r"[，,](?:那么|则)?|\s+then\s+", sentence, flags=re.I)
            if len(sides) > 1 and claim in key(sides[-1]):
                return True
        # Refuse to select a single element on an operation request. The same
        # ordered list may legitimately be recalled on a different turn.
        parts = re.split(r"[、,，→]", sentence)
        if len(parts) < 2:
            continue
        selected = any(claim in key(p) for p in parts)
        op_request = re.search(r"\b(?:pop|dequeue|remove|take out)\b|出栈|出队|取出|拿出", request, re.I)
        if not op_request:
            for rule in statements:
                op = re.search(r"([A-Za-z][\w-]*)\s*(?:就是|表示|取出|拿走|交换|returns? |removes? |takes? |swaps? )", rule)
                if op and has(request, op[1]):
                    op_request = op
                    break
        if op_request:
            ordered = _sequence(clean(sentence))
            if selected or (ordered and all(key(item) in claim for item in ordered)
                            and [claim.index(key(item)) for item in ordered] !=
                            sorted(claim.index(key(item)) for item in ordered)):
                return True
    return False
