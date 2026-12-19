"""Versioned production teaching strategies, independent of interaction mode."""

from pathlib import Path

from backend.interaction_modes import (
    PROGRAMMATIC_HISTORY_PROMPT_VERSION,
    RECEIVE_TEACHING_PROMPT_VERSION,
    get_programmatic_system_prompt,
    get_system_prompt_for_mode,
)

TEACHING_STRATEGIES = ("baseline", "a", "b", "ab")
DEFAULT_TEACHING_STRATEGY = "baseline"
# First entry is the initial strategy and the fallback for legacy sessions.
PRODUCTION_TEACHING_STRATEGIES = ("ab", "a", "b")
_PROMPTS = Path(__file__).with_name("prompts")
API_ACTION_VERSION = "v6"
API_ACTION_PROMPT = (_PROMPTS / f"teaching_actions_{API_ACTION_VERSION}.txt").read_text(encoding="utf-8")
_BASE = (_PROMPTS / "teaching_base_v1.txt").read_text(encoding="utf-8")
_STRATEGIES = {
    name: (_PROMPTS / f"teaching_{name}_v1.txt").read_text(encoding="utf-8")
    for name in TEACHING_STRATEGIES if name != "baseline"
}


def is_valid_teaching_strategy(value: object) -> bool:
    return isinstance(value, str) and value in TEACHING_STRATEGIES


def get_teaching_prompt(strategy: str, *, history: bool = False, api_actions: bool = False) -> str:
    if not is_valid_teaching_strategy(strategy):
        raise ValueError("Unknown teaching strategy")
    if strategy == "baseline":
        return (
            get_programmatic_system_prompt() if history
            else get_system_prompt_for_mode("receive_teaching")
        )
    prompt = _BASE.rstrip() + "\n\n" + _STRATEGIES[strategy].rstrip() + "\n"
    if api_actions and not history and strategy in ("a", "ab"):
        # Preserve frozen v1 prompts for local and history paths. The common
        # R1 section still defines that one family, not the entire API scope.
        prompt = (prompt.replace("按策略块和 R1 的许可", "按策略块和 API 协议 R1–R5 的许可")
                  .replace("仅允许 R1 一次应用", "仅允许 R1–R5 中的一条规则一次应用")
                  .replace("一次 R1、", "一次 R1–R5 中的一个操作、"))
    return get_programmatic_system_prompt(prompt) if history else prompt


def get_teaching_prompt_version(
    strategy: str, route: str = "ordinary", *, api_actions: bool = False
) -> str:
    if not is_valid_teaching_strategy(strategy):
        raise ValueError("Unknown teaching strategy")
    if route not in {"ordinary", "history", "clarify"}:
        raise ValueError("Unknown teaching route")
    if strategy == "baseline":
        return {
            "ordinary": RECEIVE_TEACHING_PROMPT_VERSION,
            "history": PROGRAMMATIC_HISTORY_PROMPT_VERSION,
            "clarify": "receive-teaching-v7+clarify-v1",
        }[route]
    suffix = {
        "ordinary": "history-context-b1",
        "history": "programmatic-history-v1",
        "clarify": "clarify-v1",
    }[route]
    version = f"{API_ACTION_VERSION}.0" if api_actions and route == "ordinary" else "v1"
    return f"teach-{strategy}-{version}+{suffix}"
