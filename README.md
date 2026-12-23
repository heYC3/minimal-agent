# 最小可用 Agent

这是一份后端 Agent 笔试作业：从零实现一个最小可用 Agent Runtime。主流程没有使用 LangGraph、OpenHands、OpenClaw、PI 或其他 Agent 框架。

模型只负责决策。循环、工具执行、Session、Context、异常和日志都由本仓库自己实现。

## 它能做什么

- 接收用户输入
- 判断直接回复，还是调用工具
- 执行工具后，根据结果继续循环或返回答案
- 至少 3 个工具：`calculator`、`search`（本地 mock）、`todo`（按窗口隔离）
- 工具注册：名称、描述、参数 Schema
- 解析模型输出：思考过程、工具调用、最终答案
- 同一用户多个窗口互不影响，关掉后再打开可以继续聊
- 记住当前窗口状态，支持纯对话追问和带工具的追问
- 限制单轮最大循环次数
- Context 过长时做基础压缩
- 工具失败不会让进程崩溃，错误会回到模型
- 每轮写入 trace 日志
- 测试不依赖真实 LLM API

## 运行方式

需要 Python 3.9 及以上。

```powershell
cd minimal-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. 不调用真实模型，先验证循环

```powershell
python -m agent --user userA --session window1 --mock
```

可以这样试：

- `计算 (12+3)*4`
- `查一下广州天气`
- `记待办 买牛奶`
- `列出待办`

再开另一个窗口：

```powershell
python -m agent --user userA --session window2 --mock
```

窗口 1 和窗口 2 的待办、聊天记录互相看不见。退出后再用同一个 `--session` 启动，可以接着聊。

命令行里还可以用：

- `/sessions` 查看当前用户已有窗口
- `/switch window2` 切换窗口
- `/quit` 退出

### 2. 接入真实模型

复制 `.env.example` 为 `.env`，只在本地填写：

```text
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

如果用 Gemini 的 OpenAI 兼容接口：

```text
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_MODEL=gemini-2.5-flash
```

然后：

```powershell
python -m agent --user userA --session window1
```

**不要把 API Key 写进代码，也不要提交 `.env`。** 本仓库只从环境变量读取密钥。

兼容任何 OpenAI 风格的 `/chat/completions` 接口，改 `LLM_BASE_URL` 和 `LLM_MODEL` 即可。

### 3. 跑测试

```powershell
pytest -q
```

测试使用脚本化假模型，不访问外网，也不需要 Key。

## 系统设计

一次用户发言的路径：

```text
CLI 接收输入
  -> 按 user_id + session_id 加载 Session
  -> 必要时压缩旧 Context
  -> 把用户输入写入当前窗口
  -> 循环最多 max_steps 次：
        组装 messages + 工具 Schema
        调用 LLM
        解析 thought / tool_calls / final answer
        若是工具调用：校验参数 -> 执行工具 -> 把结果写回 messages
        若是最终答案：返回给用户
  -> 保存 Session，写入 trace
```

目录职责：

| 文件 | 职责 |
|---|---|
| `agent/runtime.py` | 手写循环，决定继续还是结束 |
| `agent/parser.py` | 解析原生 tool_calls 和文本兜底格式 |
| `agent/tools.py` | 工具注册、Schema 校验、安全执行 |
| `agent/session.py` | 按用户和窗口持久化消息与待办 |
| `agent/context.py` | 组装上下文，并在过长时压缩 |
| `agent/llm.py` | 真实模型客户端、mock 客户端、测试脚本客户端 |
| `agent/trace.py` | 把每一步写成 JSONL |
| `agent/cli.py` | 命令行入口 |

为什么不用 `eval` 做计算器：模型输出不可信，计算器只允许数字和四则运算的 AST 节点。

为什么工具失败不抛到进程外：模型可以根据错误改参数；直接崩溃会让整轮对话中断。

为什么 Session 用文件而不是全局字典：进程重启后还要能继续聊；两个窗口必须落到不同文件。

## Memory 的召回时机与放置方式

这里的 memory 分成三层，故意不做成复杂长期记忆系统。

### 1. 当前窗口工作记忆

- **召回时机：** 每一轮 `run_turn` 开始时，按 `user_id + session_id` 从磁盘加载。
- **放置位置：** 作为 `session.messages` 进入模型上下文。
- **内容：** 用户原话、助手回复、工具调用、工具结果。
- **原因：** 纯对话追问和带工具追问，都依赖“上一轮到底发生了什么”。

### 2. 当前窗口待办

- **召回时机：** 每次组装 prompt 时读取；真正增删改发生在 `todo` 工具执行时。
- **放置位置：** 放进 system prompt 末尾，标题是“当前窗口待办”。
- **原因：** 待办是结构化状态，不适合只埋在聊天记录里。窗口 1 的待办不会出现在窗口 2 的 system prompt 中。

### 3. 最近一次工具结果

- **召回时机：** 每次工具执行成功后立刻写入 `session.last_tool_results`；之后每一轮组装 prompt 时再读出来。
- **放置位置：** 放进 system prompt，标题是“本窗口最近工具结果”。
- **原因：** 旧消息被压缩后，原始 calculator / search 结果可能已经不在最近 messages 里。追问“刚才那个计算结果是多少”时，不能只依赖还没被裁掉的聊天原文。

### 4. 压缩后的旧对话摘要

- **召回时机：** 历史消息过长，触发 `maybe_compress` 之后；之后每一轮都会带上。
- **放置位置：** 单独一条 system 消息，放在最近原始消息之前。
- **保留策略：** 最近若干条消息保持原文；同时把各工具最后一次结果单独保存，避免追问时只剩一句模糊摘要。
- **压缩策略：** 把更早的用户问题、工具名、助手回答、工具结果截成短摘要，写入 `session.summary`。这是基础压缩，不是向量检索。

思考过程会写入 trace，也会在当轮工具调用时留在 assistant 消息里，方便下一跳模型看到自己刚才为什么调工具。它不会单独做成跨窗口的长期记忆。

## 提交说明

按题目要求，提交内容包括：

- 本仓库代码
- 本 README
- `PROMPTS.md`：开发时用过的 AI Prompt 和问题解决记录
- `docs/architecture-q4.md`：架构设计题第 4 题作答

面试会按代码追问。阅读顺序建议是：`runtime.py` -> `parser.py` -> `tools.py` -> `session.py` -> `context.py`。
