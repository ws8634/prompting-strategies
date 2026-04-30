import subprocess
import sys
import pytest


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
        assert proc.stdout.strip() == "instruction_tuned=MODEL_ALREADY_TUNED"
        assert proc.stderr == ""

    def test_needs_auditable_reasoning(self):
        input_json = '{"task_kind": "generation", "needs_auditable_reasoning": true, "latency_budget": "relaxed", "example_budget": 0, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == "chain_of_thought=NEEDS_AUDITABLE_REASONING"
        assert proc.stderr == ""

    def test_strict_latency(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "strict", "example_budget": 10, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == "zero_shot=LATENCY_STRICT"
        assert proc.stderr == ""

    def test_tool_use_with_examples(self):
        input_json = '{"task_kind": "tool_use", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 3, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == "few_shot=TOOL_USE_WITH_EXAMPLES"
        assert proc.stderr == ""

    def test_sufficient_examples(self):
        input_json = '{"task_kind": "generation", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 5, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == "few_shot=SUFFICIENT_EXAMPLES"
        assert proc.stderr == ""

    def test_default_baseline(self):
        input_json = '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "normal", "example_budget": 1, "already_instruction_tuned": false}'
        proc = run_cli(input_json)
        assert proc.returncode == 0
        assert proc.stdout.strip() == "zero_shot=DEFAULT_BASELINE"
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
        results = []
        for _ in range(3):
            proc = run_cli(input_json)
            results.append((proc.returncode, proc.stdout.strip(), proc.stderr))
        
        for result in results[1:]:
            assert result == results[0]
