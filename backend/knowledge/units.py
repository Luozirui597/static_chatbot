"""Non-destructive edits of disjoint, literal teaching passages."""
import json
import re

from backend.knowledge.grounding import unique
from backend.teaching_intent import Intent


MASK = "▧"


def mask_values(text, ranges):
    for start, end in ranges:
        if not 0 <= start < end <= len(text):
            return ""
        text = text[:start] + MASK * (end - start) + text[end:]
    return text


def visible_text(fact) -> str:
    meta = json.loads(fact.annotation)
    if "masks" in meta:
        return mask_values(fact.content, meta["masks"])
    if not meta.get("partial"):
        return fact.content
    return "\n".join(dict.fromkeys(
        fact.content[u["start"]:u["end"]] for u in meta["units"] if "retired_by" not in u
    ))


def retire(fact, edit: Intent, message_id: int) -> bool:
    """Refuse an ambiguous update. Never create a fact from a truncated clause."""
    meta = json.loads(fact.annotation)
    old = edit.retired.strip(" .。")
    if not old or (edit.update == "correct" and not edit.replacement):
        return False
    if edit.scope and edit.scope.casefold() not in visible_text(fact).casefold():
        return False
    if not unique(visible_text(fact).casefold(), old.casefold()):
        return False
    units = [u for u in meta.get("units", []) if "retired_by" not in u]
    text = fact.content
    if units:
        matches = [u for u in units if old.casefold() in
                   (u["value"].casefold(), text[u["start"]:u["end"]].strip(" .。").casefold())]
        if len(matches) != 1:
            return False
        target = matches[0]
        quote = text[target["start"]:target["end"]]
        if edit.scope and edit.scope.casefold() not in quote.casefold():
            return False
        if target["qualified"] and old.casefold() != quote.strip(" .。").casefold():
            return False
        others = [u for u in units if u is not target]
        if any(u["start"] < target["end"] and target["start"] < u["end"] for u in others):
            return False
        # Require coverage before dropping any part of the original lesson.
        remaining = list(text)
        for u in meta["units"]:
            remaining[u["start"]:u["end"]] = " " * (u["end"] - u["start"])
        if re.search(r"\w", re.sub(r"\b(?:and|but)\b|以及|并且|同时|而且", "", "".join(remaining), flags=re.I)):
            return False
        target["retired_by"] = message_id
        meta["partial"] = bool(others)
        fact.annotation = json.dumps(meta, ensure_ascii=False)
        if others:
            return True
    elif meta["update"] == "correct":
        if old.casefold() != meta["replacement"].casefold():
            return False
    elif old.casefold() != text.strip(" .。").casefold():
        # An unparsed multi-fact message must not disappear on a partial edit.
        return False
    fact.status = "withdrawn" if edit.update == "withdraw" else "superseded"
    return True
