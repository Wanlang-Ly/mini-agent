# 最小可用 Agent（从零实现）

代码仓库：https://github.com/Wanlang-Ly/mini-agent

一个不依赖 LangGraph、OpenHands、OpenClaw、PI 等 Agent 框架的最小可用 Agent。核心运行时（消息协议、输出解析、工具注册、主循环、会话管理、上下文压缩、命令行入口）均由本项目自行实现；只使用 Python 标准库和 openai SDK 调用 DeepSeek 的模型接口。

## 功能一览

- 基本循环：接收用户输入 → 模型判断直接回复还是调用工具 → 执行工具 → 根据工具结果继续循环或返回最终答复。
- 工具系统：注册机制（名称、描述、参数 Schema）+ 四个内置工具：`calculator`、`search`（模拟）、`weather`（模拟）、`todo`。
- LLM 输出解析：提取思考过程、文本内容、工具调用（含参数校验）。
- 会话管理：多个独立会话，各自保存消息历史和待办（`Session.todos`），支持切换、续聊、本地 JSON 持久化。
- 上下文管理：最大工具循环轮次限制、历史轮数限制、字符长度阈值、超长时基础摘要压缩。
- 异常处理：模型调用失败、输出无法解析、工具不存在、参数不合法、工具执行报错、达到最大轮次、摘要失败、会话文件损坏等均有可读处理。
- 工具调用 Trace：每次工具执行记录到内存列表 `loop.trace`，包含工具名、参数、结果、是否成功；命令行会实时显示。
- 自动化测试：pytest + 预设假模型，覆盖全部验收场景，不联网、不消耗真实 API。

## 运行方式

### 1. 环境要求

- Python 3.10 及以上（本项目在 Python 3.14 验证）
- 可访问 DeepSeek 模型服务

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 `.env`

项目根目录已提供 `.env.example`；也可以直接编辑项目根目录的 `.env`：

```dotenv
DEEPSEEK_API_KEY=你的 DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

| 配置项 | 是否必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `DEEPSEEK_API_KEY` | 必填 | 无 | 在 DeepSeek 平台申请的 API Key；缺失时启动会给出明确提示 |
| `DEEPSEEK_BASE_URL` | 可选 | `https://api.deepseek.com` | 模型服务地址 |
| `DEEPSEEK_MODEL` | 可选 | `deepseek-chat` | 模型名称 |

说明：系统环境变量优先于 `.env` 中的同名配置（`load_dotenv(override=False)`）。`.env` 已被 `.gitignore` 忽略，不会提交到 GitHub。

### 4. 启动命令行 Agent

```bash
python main.py
```

命令行支持：

| 命令 | 作用 |
| --- | --- |
| `/new` | 新建会话并切换过去（如 `session-2`） |
| `/list` | 列出全部会话及消息、待办数量（`*` 表示当前会话） |
| `/switch <会话编号>` | 切换到指定会话继续聊 |
| `/help` | 查看命令说明 |
| `/quit` | 退出程序 |

直接输入文字（不以 `/` 开头）即在当前会话中和 Agent 对话。

**验收演示步骤（两个独立窗口场景）**

1. 运行 `python main.py`，首次启动会自动创建并进入 `session-1`（窗口 1）。
2. 输入：`帮我查一下北京今天的天气，并把带伞记成待办`。
3. 输入 `/new` 创建并进入 `session-2`（窗口 2）。
4. 输入：`帮我写周报，并记待办：写周报`。
5. 输入 `/list`，可以看到两个会话各自的消息数和待办数。
6. 输入 `/switch session-1` 切回窗口 1，继续追问：`刚才的天气再说一遍`，或再记一个待办：`再记一个待办：写总结`。
7. 输入 `/quit` 退出；再次运行 `python main.py`，用 `/list` 和 `/switch` 可以看到两个会话的历史和待办都还在，彼此互不影响。

### 5. 调试脚本

```bash
# 只验证配置和模型连通性
python check_model.py "你好"

# 验证一次输入内的多轮工具循环与 trace
python check_loop.py "请查一下北京今天的天气，并把带伞加入待办"
```

### 6. 运行自动化测试

```bash
python -m pytest -q
```

测试全部使用预设的“假模型”回复，不联网、不消耗真实 API。当前共 127 个测试全部通过。

## 系统设计

### 目录结构

```text
.
├── main.py                  # 正式命令行入口
├── .env.example             # 配置示例（不含真实密钥）
├── requirements.txt         # 依赖：openai、python-dotenv、pytest
├── check_model.py           # 模块 1 最小连通性检查入口
├── check_loop.py            # 模块 4 最小循环调试入口
├── miniagent/
│   ├── config.py            # .env 读取与配置校验
│   ├── llm.py               # DeepSeek 模型调用封装与异常转换
│   ├── messages.py          # UserMessage / AssistantMessage / ToolMessage 与格式转换
│   ├── parser.py            # 提取思考过程、工具调用、最终答案
│   ├── tools.py             # ToolRegistry 与四个内置工具
│   ├── loop.py              # Agent 主循环、trace、最大轮次、异常处理
│   ├── session.py           # Session / SessionManager 与 JSON 持久化
│   ├── context.py           # 上下文长度估算与基础压缩
│   └── cli.py               # 命令行交互逻辑
├── tests/                   # 单元测试 + 验收场景自动化测试
├── data/sessions.json       # 运行后自动生成的本地会话文件（已 gitignore）
├── README.md
└── AI Prompt 与问题解决记录.md  # AI Prompt 与问题解决记录
```

### 一次对话的完整数据流

```text
用户输入
  → CLI 接收，交给 SessionManager.chat
  → Session 取出自己的 messages 作为历史
  → AgentLoop.run 追加本轮用户消息
  → context.build_model_messages 判断是否需要压缩（只影响本次请求）
  → LLMClient.chat 把消息和工具说明书发给 DeepSeek
  → parser.parse_response 解析思考过程 / 工具调用 / 最终答案
  → 若调用工具：ToolRegistry.execute 校验参数并执行
       → 追加 TraceRecord 到 loop.trace
       → 把工具调用请求和工具结果成对追加回本轮上下文，继续循环
  → 若最终答复：返回 LoopResult
  → SessionManager 用返回的原始消息整体替换 session.messages，并保存 JSON
```

### 主循环（AgentLoop）

- Step one：接收用户输入并追加为 `UserMessage`。
- Step two：把“系统提示词 + 上下文 + 工具说明书”发给模型，由解析器判断是直接回复还是调用工具。
- Step three：若调用工具，依次执行，记录 trace，并把“工具调用请求 + 工具结果”成对追加到上下文中。
- Step four：若工具结果之后模型仍要调用工具且未超过 `max_rounds`（默认 5 轮），继续循环；否则返回最终答复或最大轮次提示。
- 模型调用失败、输出无法解析时返回可读提示，循环对象仍可继续使用。
- 工具执行失败不会让程序崩溃，错误结果会作为工具结果返回给模型，由模型决定继续或直接回答。

### 工具注册机制

`ToolRegistry` 维护工具表，每个工具包含名称、描述、参数 Schema 和执行函数：

- `register(name, description, parameters, func, accepts_session=False)`：注册工具。
- `schemas()`：导出全部工具说明书（OpenAI 兼容格式），传给模型由其自主决策调用。
- `execute(name, arguments, session=None)`：执行前做简单 Schema 校验（必填项、类型、枚举、未知参数）；工具不存在、参数错误、执行异常都统一返回“工具执行失败：原因”的字符串，不抛出到主流程。

内置工具：

| 工具名 | 作用 | 参数 Schema 要点 |
| --- | --- | --- |
| `calculator` | 四则运算与括号计算，使用 AST 安全求值，不执行任意代码 | `expression`（必填字符串） |
| `search` | 模拟搜索，按关键词返回预置资料 | `query`（必填字符串） |
| `weather` | 模拟天气，按城市返回预置天气（北京/上海/广州/深圳） | `city`（必填字符串） |
| `todo` | 管理当前会话待办：`add` 添加、`list` 查看；读写 `session.todos` | `action`（必填，枚举 add/list）、`text`（add 时必填） |

`todo` 是唯一需要会话对象的工具：主循环调用 `registry.execute(..., session=session)` 时传入当前会话，因此不同会话的待办互相隔离。

### 消息结构

- `UserMessage(content)`：用户输入。
- `AssistantMessage(content, thinking, tool_calls)`：助手回复，可带思考过程和多个工具调用请求。
- `ToolMessage(content, tool_call_id)`：工具执行结果，通过 `tool_call_id` 对应请求。
- `Message` 是三类消息的联合类型。
- 每个类支持 `to_dict()` 保存到会话文件，`message_from_dict()` 按角色还原；`to_openai_messages()` 组装发给模型的列表。
- `thinking` 会保存在会话文件中（便于排查），但发给模型时一律丢弃，符合 DeepSeek 对 reasoning 内容不回传的约定，也节省上下文长度。

### 会话与持久化

- `Session`：`id`、`messages`、`todos`（待办字段名固定为 `todos`）。
- `SessionManager`：创建（`session-1`、`session-2`……）、列出、获取、切换、聊天并自动保存。
- 默认保存路径为 `data/sessions.json`，格式为按会话编号索引的 JSON；`data/` 已加入 `.gitignore`，不会误提交聊天记录。
- 启动时若没有会话会自动创建 `session-1`；已有会话时默认选中最后一个。
- 会话文件损坏或结构不对时给出可读错误并退出，不会静默清空历史。

### 异常处理与 Trace

| 异常情况 | 处理方式 |
| --- | --- |
| 缺少 API Key / 配置错误 | 启动时提示配置错误 |
| 模型鉴权、超时、网络、限流、服务报错 | `LLMClient` 转成可读 `LLMError`，主循环返回“模型调用失败：……” |
| 模型输出无法解析（空响应、JSON 参数不合法、缺少 id/工具名等） | 主循环返回“模型回复无法解析：……”，程序继续可用 |
| 模型调用不存在的工具 | `ToolRegistry` 返回“工具执行失败：不存在名为……的工具”，trace 记为失败，模型可继续处理 |
| 工具参数缺失、类型不对、枚举不合法、多余参数 | Schema 校验返回可读失败结果，trace 记为失败 |
| 工具内部报错（如除数为 0） | 统一捕获返回“工具执行失败：……”，trace 记为失败 |
| 单次输入达到最大工具循环轮次 | 停止循环并返回“已达到单次提问的最大工具循环轮次（N 轮），已停止。” |
| 摘要生成失败 | 退化为丢弃最旧轮次，只发送最近原文，当前请求继续 |
| 会话文件损坏 | 启动时提示“会话文件错误：……”，不覆盖原文件 |

Trace 说明：

- 存储在 `AgentLoop.trace` 内存列表中，每条 `TraceRecord` 包含 `tool_name`、`arguments`、`result`、`success`。
- 不写文件，也没有独立日志模块；重启程序后 trace 清空。
- 命令行每次回复前会打印本轮新增的工具调用记录，例如：`[工具] weather 参数={'city': '北京'} 成功：北京：晴，15~25℃，东风 2 级。`
- 自动化测试可直接检查 `loop.trace`。

## Memory 的召回时机与放置方式

这里没有向量数据库、嵌入检索或长期记忆库；所谓 memory 就是当前会话保存的消息历史和待办数据。

### 保存什么

| 信息 | 是否保存到会话 | 是否发给模型 | 说明 |
| --- | --- | --- | --- |
| 用户输入 | 是 | 是 | 保存在 `session.messages` |
| 助手最终答复 | 是 | 是 | 保存在 `session.messages` |
| 工具调用请求（工具名、参数） | 是 | 是 | 与工具结果成对保留 |
| 工具执行结果（成功或失败文本） | 是 | 是 | 支持“那明天呢”“把刚才结果记成待办”等带工具追问 |
| 助手思考过程 `thinking` | 是 | 否 | 保存在会话和消息记录中，回传模型时丢弃 |
| 待办列表 | 是（`session.todos`） | 通过 `todo` 工具按需查询 | 不依赖聊天历史是否已被压缩 |

### 召回时机

- **每次模型调用前**进行组装：包括同一用户提问内的每一轮工具循环。不是在程序启动时一次性加载，也不会加载其他会话的历史。
- `SessionManager.chat(session_id, user_input, loop)` 只把该会话的 `session.messages` 作为 `history` 传给主循环，因此会话之间天然隔离。
- 纯对话追问依赖历史里的用户输入和助手最终答复；带工具追问依赖历史里成对保存的工具调用请求和工具结果。
- 待办由 `todo` 工具实时读写 `session.todos`；即使聊天历史被压缩，模型需要时仍可调用 `todo` 的 `list` 查看完整待办。

### 放置方式

发给模型的请求顺序固定为：

1. **系统提示词**（角色、工具使用规则、回答要求）。
2. **之前对话摘要**（仅当触发压缩时存在）：以 `【之前对话摘要】` 标题拼接在系统提示词之后，位于最近原文之前。
3. **最近若干轮原文**（从旧到新）：用户消息、助手最终答复、成对的工具调用请求与工具结果；`tool_call_id` 保持一致。
4. **本轮用户输入**（位于最后）。

摘要只修改“发给大模型的内容”。`session.messages`、`LoopResult.messages` 和本地 `data/sessions.json` 中保存的始终是完整原始历史，不会插入摘要消息。

### 压缩规则

- 默认阈值：上下文估算超过 **2000 字符**，或历史对话超过 **最近 3 轮**上限时触发（构造 `AgentLoop` 时可通过 `context_char_limit`、`max_history_rounds` 调整）。
- 长度用发给模型的消息 JSON 字符数估算，不做精确 tokenizer 计费统计。
- 按用户输入划分轮次，同一轮里的工具调用请求和工具结果不会被拆开。
- 把较早轮次（包含其中的工具调用和工具结果）交给模型生成简短摘要；只保留至少最近 1 轮原文。
- 摘要调用不带工具，是在触发压缩时额外增加的一次模型调用。
- 摘要生成失败（模型调用失败或输出无法解析）时，丢弃较早轮次，只发送最近原文，保证当前请求继续。
- 只有一轮对话且超过长度阈值时没有更早内容可压缩，原样发送。
- 不做：向量检索/RAG、多层分级摘要、长期记忆库、知识图谱、按重要性加权的复杂压缩。

## 自动化测试

| 测试文件 | 覆盖内容 |
| --- | --- |
| `tests/test_config.py`、`tests/test_llm.py` | 配置读取、默认值、错误信息、模型调用封装与异常转换 |
| `tests/test_messages.py`、`tests/test_parser.py` | 三类消息、格式转换、思考/工具调用/最终答复解析与异常 |
| `tests/test_tools.py` | 注册机制、Schema 校验、四个工具、错误统一捕获、会话待办隔离 |
| `tests/test_loop.py` | 主循环四步、trace、多轮工具、最终答复、最大轮次、模型/解析异常、历史保留 |
| `tests/test_session.py` | 会话创建/列表/切换、本地持久化、重载恢复、两个窗口隔离、追问 |
| `tests/test_context.py` | 上下文估算、字符/轮数触发压缩、摘要位置、工具配对、摘要失败退化、原始历史不变 |
| `tests/test_scenarios.py` | 8 个验收场景各自一个自动化测试（见下） |
| `tests/test_cli.py` | 命令行创建/切换/聊天/错误命令/EOF 退出 |

8 个验收场景对应测试（均在 `tests/test_scenarios.py`）：

1. 窗口 1 查天气并记待办（含 trace 校验）
2. 窗口 2 写周报并记待办（与窗口 1 隔离）
3. 会话切换与续聊（历史各自保留、持久化恢复）
4. 纯对话追问
5. 带工具追问（利用历史中的工具结果继续调用工具）
6. 最大轮次限制
7. 上下文压缩（只改发给模型的内容，原始会话历史与文件不变）
8. 工具异常（不存在的工具、参数不合法、工具内部报错，程序不崩溃且 trace 有记录）

自动化测试采用“假模型”方案：测试时用预设回复驱动，不联网、不花钱、结果稳定；真实 DeepSeek 的手工验证通过 `check_model.py`、`check_loop.py` 或 `python main.py` 完成。

## 范围说明

本项目严格按题目最小要求实现，不包含：登录注册、多用户权限、真实搜索/天气接口、网页界面、云部署、Docker、数据库、监控告警、向量数据库、RAG、多层摘要、长期记忆、压力测试。

AI Prompt 与问题解决记录见 [AI Prompt 与问题解决记录.md](AI%20Prompt%20与问题解决记录.md)。
