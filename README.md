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

### 安装依赖

在干净的虚拟环境中执行以下命令安装依赖和包：

```bash
pip install -e ".[dev]"
```

### 通过管道传入示例 JSON

使用 `echo` 管道将 JSON 输入传给 CLI 工具，示例如下：

```bash
echo '{"task_kind": "classification", "needs_auditable_reasoning": false, "latency_budget": "strict", "example_budget": 10, "already_instruction_tuned": false}' | python -m prompting_strategy
```

输入 JSON 必须包含以下键：
- `task_kind`: 字符串，取值为 `classification`、`generation`、`tool_use` 之一
- `needs_auditable_reasoning`: 布尔值，表示是否需要可审计的推理过程
- `latency_budget`: 字符串，取值为 `strict`、`normal`、`relaxed` 之一
- `example_budget`: 非负整数，表示可用示例槽位数
- `already_instruction_tuned`: 布尔值，表示模型是否已进行过指令微调

输出格式为 `strategy=RationaleCode`，例如 `zero_shot=LATENCY_STRICT`。

### 运行 pytest

执行以下命令运行所有测试：

```bash
pytest -v
```

测试覆盖：
- 成功路径：不同输入参数组合，验证正确的策略选择和理由码
- 失败路径：非法 JSON、缺键、类型错误、非法枚举值等场景，验证退出码为 2 且 stderr 以 `ERR:` 开头
- 确定性验证：同一输入多次运行输出一致

## 参考实现

- `src/prompting_strategy/`: Python 包源代码
- `src/prompting_strategy/constants.py`: 策略常量和理由码定义（单一事实来源）
- `src/prompting_strategy/decision.py`: 决策逻辑和 CLI 入口
- `tests/test_cli.py`: pytest 测试用例
