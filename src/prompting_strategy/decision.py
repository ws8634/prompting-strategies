import json
import sys
from typing import Dict, Tuple, List, Callable

from prompting_strategy.constants import (
    ZERO_SHOT,
    FEW_SHOT,
    CHAIN_OF_THOUGHT,
    INSTRUCTION_TUNED,
    MODEL_ALREADY_TUNED,
    NEEDS_AUDITABLE_REASONING,
    LATENCY_STRICT,
    TOOL_USE_WITH_EXAMPLES,
    SUFFICIENT_EXAMPLES,
    DEFAULT_BASELINE,
    VALID_TASK_KINDS,
    VALID_LATENCY_BUDGETS,
)

InputType = Dict[str, str | bool | int]
RuleType = Tuple[Callable[[InputType], bool], str, str]


RULES: List[RuleType] = [
    (lambda i: i.get("already_instruction_tuned") is True, INSTRUCTION_TUNED, MODEL_ALREADY_TUNED),
    (lambda i: i.get("needs_auditable_reasoning") is True, CHAIN_OF_THOUGHT, NEEDS_AUDITABLE_REASONING),
    (lambda i: i.get("latency_budget") == "strict", ZERO_SHOT, LATENCY_STRICT),
    (
        lambda i: i.get("task_kind") == "tool_use" and i.get("example_budget", 0) >= 2,
        FEW_SHOT,
        TOOL_USE_WITH_EXAMPLES,
    ),
    (lambda i: i.get("example_budget", 0) >= 3, FEW_SHOT, SUFFICIENT_EXAMPLES),
    (lambda i: True, ZERO_SHOT, DEFAULT_BASELINE),
]


def validate_input(data: dict) -> str | None:
    required_keys = {
        "task_kind",
        "needs_auditable_reasoning",
        "latency_budget",
        "example_budget",
        "already_instruction_tuned",
    }

    for key in required_keys:
        if key not in data:
            return f"Missing required key: {key}"

    if not isinstance(data["task_kind"], str) or data["task_kind"] not in VALID_TASK_KINDS:
        return f"Invalid task_kind: must be one of {VALID_TASK_KINDS}"

    if not isinstance(data["needs_auditable_reasoning"], bool):
        return "Invalid needs_auditable_reasoning: must be boolean"

    if not isinstance(data["latency_budget"], str) or data["latency_budget"] not in VALID_LATENCY_BUDGETS:
        return f"Invalid latency_budget: must be one of {VALID_LATENCY_BUDGETS}"

    if not isinstance(data["example_budget"], int) or data["example_budget"] < 0:
        return "Invalid example_budget: must be non-negative integer"

    if not isinstance(data["already_instruction_tuned"], bool):
        return "Invalid already_instruction_tuned: must be boolean"

    return None


def decide_strategy(data: InputType) -> Tuple[str, str]:
    for condition, strategy, rationale in RULES:
        if condition(data):
            return strategy, rationale
    return ZERO_SHOT, DEFAULT_BASELINE


def parse_input(input_str: str) -> Tuple[dict | None, str | None]:
    try:
        data = json.loads(input_str)
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON: {e}"
    return data, None


def main():
    input_line = sys.stdin.readline().strip()

    data, error = parse_input(input_line)
    if error:
        print(f"ERR: {error}", file=sys.stderr)
        sys.exit(2)

    error = validate_input(data)
    if error:
        print(f"ERR: {error}", file=sys.stderr)
        sys.exit(2)

    strategy, rationale = decide_strategy(data)
    print(f"{strategy}={rationale}")
    sys.exit(0)


if __name__ == "__main__":
    main()
