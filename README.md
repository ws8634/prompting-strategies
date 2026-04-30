# Prompt 选型策略

## 项目要求

对比零样本、少样本、思维链、指令微调的原理差异，说明不同业务场景下的 Prompt 选型策略。

## 核心要点

1. 零样本（Zero-shot）原理
2. 少样本（Few-shot）原理
3. 思维链（Chain-of-Thought）原理
4. 指令微调（Instruction Tuning）原理
5. 业务场景选型策略

### 四类手段原理及业务选型简述

- **零样本**：不提供任何任务示例，直接依赖模型预训练知识完成任务。适用于延迟敏感、任务简单且无需专用示例的场景。
- **少样本**：在 Prompt 中提供若干输入输出示例，引导模型理解任务模式。适用于有可用示例、延迟预算充裕且需要提升任务特异性的场景。
- **思维链**：引导模型生成中间推理步骤，将复杂问题分解。适用于需要可审计推理过程或涉及多步推理的复杂任务。
- **指令微调**：通过在指令格式数据上微调模型，使其更好地遵循自然语言指令。适用于高频调用的稳定任务，可长期降低推理成本。

详细选型说明请参阅 [docs/prompt-strategy.md](docs/prompt-strategy.md)。

## 运行与验收

在干净的虚拟环境中执行 `pip install -e ".[dev]"` 安装依赖，然后通过管道传入 JSON 运行 CLI：`echo '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "strict", "example_budget": 10, "already_instruction_tuned": false}' | python -m prompting_strategy`，输入需包含 task_kind（classification/generation/tool_use）、needs_auditable_reasoning（布尔）、latency_budget（strict/normal/relaxed）、example_budget（非负整数）、already_instruction_tuned（布尔）五个键，成功时输出一行 `strategy=RationaleCode` 格式，失败时退出码为 2 且 stderr 单行以 `ERR:` 开头。执行 `pytest -v` 运行所有测试，验证成功路径、失败路径及输出确定性。

## 参考实现

- `src/prompting_strategy/`: Python 包源代码
- `src/prompting_strategy/constants.py`: 策略常量和理由码定义（单一事实来源）
- `src/prompting_strategy/__main__.py`: CLI 模块入口
- `src/prompting_strategy/decision.py`: 决策逻辑实现
- `tests/test_cli.py`: pytest 测试用例
