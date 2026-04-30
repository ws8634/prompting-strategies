import subprocess
import sys
import pytest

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
)


def run_cli(input_json: str):
    proc = subprocess.run(
        [sys.executable, "-m", "prompting_strategy"],
        input=input_json,
        capture_output=True,
        text=True,
    )
    return proc


class TestSuccessCases:
    def test_instruction_tuned_model(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 5, "already_instruction_tuned": true}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{INSTRUCTION_TUNED}={MODEL_ALREADY_TUNED}"
        assert proc.stderr == ""

    def test_needs_auditable_reasoning(self):
        input_json = '{"task_kind": "generation", "needs_auditable_reasoning": true, "latency_budget": "relaxed", "example_budget": 0, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{CHAIN_OF_THOUGHT}={NEEDS_AUDITABLE_REASONING}"
        assert proc.stderr == ""

    def test_strict_latency(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "strict", "example_budget": 10, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{ZERO_SHOT}={LATENCY_STRICT}"
        assert proc.stderr == ""

    def test_tool_use_with_examples(self):
        input_json = '{"task_kind": "tool_use", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 3, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{FEW_SHOT}={TOOL_USE_WITH_EXAMPLES}"
        assert proc.stderr == ""

    def test_sufficient_examples(self):
        input_json = '{"task_kind": "generation", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 5, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{FEW_SHOT}={SUFFICIENT_EXAMPLES}"
        assert proc.stderr == ""

    def test_default_baseline(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 1, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{ZERO_SHOT}={DEFAULT_BASELINE}"
        assert proc.stderr == ""


class TestFailureCases:
    def test_invalid_json(self):
        input_json = "this is not valid json"
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""

    def test_missing_key(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 5}'
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""

    def test_invalid_task_kind(self):
        input_json = '{"task_kind": "invalid_type", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 5, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""

    def test_invalid_latency_budget(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "invalid", "example_budget": 5, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""

    def test_negative_example_budget(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": -1, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""

    def test_non_integer_example_budget(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": "5", "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 2
        assert proc.stderr.startswith("ERR:")
        assert proc.stdout == ""


class TestDeterminism:
    def test_repeatable_output(self):
        input_json = '{"task_kind": "generation", "needs_auditable_reasoning": true, "latency_budget": "relaxed", "example_budget": 0, "already_instruction_tuned": false}'
        expected = f"{CHAIN_OF_THOUGHT}={NEEDS_AUDITABLE_REASONING}"
        results = []
        for _ in range(3):
            proc = run_cli(input_json)
            results.append((proc.returncode, proc.stdout.strip(), proc.stderr))
        
        for result in results:
            assert result == (0, expected, "")
