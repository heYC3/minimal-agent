# 最小可用 Agent

这是我这次后端 Agent 笔试的作业。题目要求从零实现一个最小可用 Agent，主流程不能依赖 LangGraph、OpenHands、OpenClaw、PI 这类框架，所以循环、工具调用、Session 和 Context 都是我自己写的。

模型只负责决定下一步是直接回答，还是调用工具。真正执行工具、保存窗口状态、限制轮次和记录日志，都在本仓库的 Runtime 里完成。

## 已实现内容

- 接收用户输入，判断直接回复还是调用工具
- 工具执行后，根据结果继续循环或返回答案
- 三个工具：`calculator`、`search`（本地 mock）、`todo`（按窗口隔离）
- 工具注册信息包含名称、描述和参数 Schema，由模型按 Schema 决定是否调用
- 解析模型输出中的思考过程、工具调用或最终答案
- 同一用户的不同窗口使用不同 Session，互不影响，关闭后可以继续
- 支持纯对话追问和带工具的追问
- 单轮最大循环次数限制
- Context 过长时做基础压缩
- 工具失败时返回错误信息，不中断整个进程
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

### 不调用真实模型

```powershell
python -m agent --user userA --session window1 --mock
```

可以依次试：

- `计算 (12+3)*4`
- `查一下广州天气`
- `记待办 买牛奶`
- `列出待办`

再开另一个窗口：

```powershell
python -m agent --user userA --session window2 --mock
```

窗口 1 和窗口 2 的待办、聊天记录互相看不见。退出后用同一个 `--session` 再启动，可以接着聊。

命令行还支持：

- `/sessions` 查看当前用户已有窗口
- `/switch window2` 切换窗口
- `/quit` 退出

### 接入真实模型

复制 `.env.example` 为 `.env`，只在本地填写 Key：

```text
LLM_API_KEY=
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

如果使用 Gemini 的 OpenAI 兼容接口：

```text
LLM_API_KEY=
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_MODEL=gemini-2.5-flash
```

然后运行：

```powershell
python -m agent --user userA --session window1
```

仓库里不包含真实 API Key。程序只从环境变量或本地 `.env` 读取。

### 跑测试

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

计算器没有使用 `eval`。表达式来自模型输出，我只允许数字和四则运算相关的 AST 节点。

工具执行失败时，错误会作为工具结果返回给模型，而不是直接让进程退出。这样模型可以根据错误改参数，或者向用户说明失败原因。

Session 使用文件保存，而不是进程内全局字典。这样进程重启后还能继续聊，两个窗口也会落到不同文件。

## Memory 的召回时机与放置方式

这里的 memory 分成四层，没有做复杂的长期记忆系统。

### 1. 当前窗口工作记忆

- 召回时机：每一轮 `run_turn` 开始时，按 `user_id + session_id` 从磁盘加载。
- 放置位置：作为 `session.messages` 进入模型上下文。
- 内容：用户原话、助手回复、工具调用、工具结果。
- 原因：纯对话追问和带工具追问，都依赖上一轮实际发生了什么。

### 2. 当前窗口待办

- 召回时机：每次组装 prompt 时读取；真正增删改发生在 `todo` 工具执行时。
- 放置位置：放进 system prompt，标题是“当前窗口待办”。
- 原因：待办是结构化状态。窗口 1 的待办不会出现在窗口 2 的 system prompt 中。

### 3. 最近一次工具结果

- 召回时机：每次工具执行后写入 `session.last_tool_results`；之后每一轮组装 prompt 时再读出来。
- 放置位置：放进 system prompt，标题是“本窗口最近工具结果”。
- 原因：旧消息被压缩后，原始 calculator / search 结果可能已经不在最近 messages 里。追问“刚才那个计算结果是多少”时，不能只依赖还没被裁掉的聊天原文。

### 4. 压缩后的旧对话摘要

- 召回时机：历史消息过长，触发 `maybe_compress` 之后；之后每一轮都会带上。
- 放置位置：单独一条 system 消息，放在最近原始消息之前。
- 保留策略：最近若干条消息保持原文；同时把各工具最后一次结果单独保存。
- 压缩策略：把更早的用户问题、工具名、助手回答、工具结果截成短摘要，写入 `session.summary`。这是基础压缩，不是向量检索。

思考过程会写入 trace。如果当轮发生了工具调用，思考也会留在 assistant 消息里，方便下一跳模型看到刚才为什么调工具。它不会单独做成跨窗口的长期记忆。

## 仓库内容

- 代码与测试
- 本 README
- `PROMPTS.md`：开发过程中使用的 AI Prompt 和问题解决记录
- `docs/architecture-q4.md`：架构设计题第 4 题作答
