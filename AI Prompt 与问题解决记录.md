# AI Prompt 与问题解决记录

## 一、开发方式与用户确认的技术选型

本项目允许使用 AI 工具辅助开发，但核心 Agent Runtime 全部自行实现，未使用 LangGraph、OpenHands、OpenClaw、PI 等 Agent 框架。与 AI 协作采用“先规划、逐模块实现、每模块用户 review 后再继续”的方式。

用户确认的选型：

- 开发语言：Python
- 大模型：DeepSeek，模型名、服务地址、API Key 从 `.env` 读取
- 交互方式：命令行单程序内切换会话
- 会话保存：本地 JSON 文件
- 自动化测试：预设假模型驱动，不联网、不消耗真实 API；另保留真实模型手工验收

## 二、主要 Prompt 记录

### 初始任务 Prompt

```text
我想从零实现一个最小可用 Agent，要求如下：
要求1：从零完成，不能依赖现有 agent 框架（langgraph/openhands/openclaw/PI）完成主流程，
允许使用任何 AI 工具辅助开发，但核心 Agent Runtime 需要自行实现。
要求2：实现基本循环
  Step one 接收用户输入
  Step two 判断是直接回复，还是调用工具
  Step three 调用工具
  Step four 根据工具结果判断是继续 loop，还是返回结果给用户
工具相关：至少实现三个工具 calculator、search（可 mock）、read_docs/todo/weather；
实现工具注册机制（名称、描述、参数 Schema），LLM 基于 Schema 自主决策调用；
实现 LLM 输出解析逻辑，提取思考过程、工具调用或最终答案。
session 管理：用户 A 窗口 1 查天气记待办、窗口 2 写周报记待办，两个窗口是独立 session，
可随时接着聊且互不影响。
context 管理：最大轮次限制、持续对话记住之前状态、支持纯对话追问和带工具追问、
基础压缩（复杂压缩不实现）；自行判断哪些信息适合塞入 context。
额外要求：基本异常处理、工具调用 trace 或执行日志。
提交内容：代码链接、README（运行方式、系统设计、memory 召回时机与放置方式说明）、
AI Prompt 与问题解决记录。
先按 6-8 个模块输出规划，只输出规划不写代码；最小可用优先；不额外增加题干没提的功能。
```

### 规划与调整 Prompt

```text
1. 删除模块6，模块4的第三步加入工具调用 trace：每次执行工具追加一条记录，
   包含工具名、参数、执行结果等关键信息即可（不需要落文件，用列表存储即可）。
2. 模块8 每个场景需要一个自动化的测试。
```

### 模块 1 Prompt

```text
规划通过。
开发语言：Python
大模型：Deepseek，网址 模型名称 密钥走.env
交互方式选A，会话也选A，自动化测试也选A
先做第一个模块。做完我 review，没问题再继续下一个。
```

### 模块 2 Prompt

```text
可以继续模块2。只做这个模块，最小可用优先。允许最小改动已有文件，
但要说明改了什么、为什么。
```

### 消息结构重构 Prompt

```text
改 messages.py：Message 拆成 UserMessage / AssistantMessage / ToolMessage 三个 dataclass，
加联合类型 Message；所有用到原来 Message 类的函数也需要重写；相关测试文件也需要重写。
其他文件不动。
```

### 模块 3 Prompt

```text
继续模块3。只做这个模块，最小可用优先；允许最小改动已有文件，但要说明改了什么、为什么。
```

### 模块 4 Prompt

```text
继续模块4。只做这个模块，最小可用优先；允许最小改动已有文件，但要说明改了什么、为什么。
```

### 模块 5 Prompt

```text
继续模块5（会话管理与上下文组装）。只做这个模块，最小可用优先；
允许最小改动已有文件，但要说明改了什么、为什么。注意 Session 的待办字段名必须是 todos
```

### 模块 6 Prompt

```text
继续模块6。只做这个模块，最小可用优先；允许最小改动已有文件，但要说明改了什么、为什么。
注意：压缩只修改发给大模型的内容，session.messages 原始历史不能更改。
```

### 模块 7 Prompt

```text
继续模块7。只做这个模块，最小可用优先；允许最小改动已有文件，但要说明改了什么、为什么。
```

## 三、问题解决记录

| 问题 / 决策点 | 处理方案 | 原因 |
| --- | --- | --- |
| 不使用 Agent 框架，如何调 DeepSeek | 只用 `openai` SDK 配置 `base_url` 调 DeepSeek 的 OpenAI 兼容接口；循环、解析、工具、会话、压缩全部自写 | 满足要求 1，核心运行时可控 |
| API Key 管理 | 配置放 `.env`，`.env` 加入 `.gitignore`，提供 `.env.example`；Key 缺失在读取配置时提示，错误信息不包含密钥 | 避免密钥进入代码仓库和日志 |
| 模型原始输出解析 | 优先读取 DeepSeek 的 `reasoning_content`；没有该字段时兼容 `<think>...</think>` 约定格式；工具参数要求合法 JSON 对象，失败统一抛 `ParseError` | 提取思考过程、工具调用或最终答案，异常交给主循环可读处理 |
| 同时返回文本和工具调用 | 判定为非最终答复（`has_tool_calls=True`、`is_final=False`），文本和工具调用一并保留 | 模型可能先说一句话再调用工具，不能提前结束循环 |
| 消息类型拆分 | 按用户要求将 `Message` 拆成 `UserMessage`、`AssistantMessage`、`ToolMessage`，加联合类型 `Message`；字典还原改为 `message_from_dict` | 类型清晰，避免用角色字符串约束所有字段 |
| `thinking` 是否回传模型 | 保存到会话文件和内存对象，但 `to_openai_message` 丢弃 | 符合 DeepSeek reasoning 不回传的约定，也节省上下文 |
| 工具模块保持最小 | 所有工具放单个文件，`ToolRegistry` 自动注册 4 个工具；参数校验只支持基础类型、必填、枚举、多余参数；文件控制在 200 行内（最终 199 行） | 避免过度设计 |
| 计算器安全性 | 用 `ast` 只允许数字、加减乘除、括号和一元正负号，不调用 `eval`，禁止函数调用、属性、幂运算等 | 防止执行任意代码 |
| 待办跨会话隔离 | `todo` 工具读写 `session.todos`，注册时标记 `accepts_session=True`；主循环执行工具时传入当前会话对象 | 满足 Session 待办字段名要求和窗口隔离 |
| 工具失败不崩溃 | `ToolRegistry.execute` 捕获全部异常，统一返回“工具执行失败：原因”字符串；主循环把它作为工具结果交还模型并继续循环 | 模型可根据错误自行调整，不让程序崩溃 |
| 工具调用 trace | `AgentLoop.trace` 内存列表，每条包含工具名、参数、结果、是否成功；不落文件；命令行实时打印 | 满足 trace 要求且保持简单 |
| 最大工具循环轮次 | 默认 5 轮，可通过 `AgentLoop(..., max_rounds=N)` 配置；达到上限停止并返回提示 | 防止模型反复调用工具停不下来 |
| 模型调用失败 / 解析失败 | 返回可读 `LoopResult.reply`，不抛异常；循环对象之后仍可继续使用 | 满足基本异常处理 |
| 会话持久化 | `SessionManager` 读写 `data/sessions.json`；`data/` 加入 `.gitignore`；文件损坏给出可读错误 | 重启程序可续聊，同时不把聊天记录提交到 GitHub |
| 追问支持 | 会话保存完整历史（含工具调用请求和工具结果）；每轮传给模型时成对保留 | 纯对话追问和带工具追问都依赖这些历史信息 |
| 上下文压缩不污染原始历史 | 新增 `context.py` 在调用模型前生成请求消息；摘要只拼进本次请求的系统消息；`AgentLoop` 返回的 `LoopResult.messages` 与 `session.messages` 始终是原始消息；本地保存同样不含摘要 | 满足“压缩只修改发给大模型的内容，session.messages 原始历史不能更改” |
| 压缩失败退化 | 摘要模型调用失败或输出无法解析时，丢弃较早轮次，只发送最近原文 | 保证当前请求可以继续 |
| 工具调用与结果不被压缩拆散 | 按 `UserMessage` 切分轮次；保留最近 N 轮原文，较早轮次整体格式化进摘要输入 | 避免出现“调用了工具却找不到结果”的残缺上下文 |
| 自动化测试不稳定 / 花钱 | 所有测试使用假 LLM 按脚本返回，不联网；真实模型只做手工验证 | 测试快速、免费、可重复，符合选型 A |
| 窗口 1/2 两个独立会话 | 命令行 `/new`、`/switch`、`/list` 管理多个 `Session`，每个 Session 有自己的 `messages` 和 `todos`，分别保存到同一个 JSON 文件的不同键 | 复现题目场景且互不影响 |

## 四、验证记录

- 单元测试与验收场景测试：`python -m pytest -q` → **127 passed**。
- 真实模型连通性：`python check_model.py "你好"` 调用 DeepSeek 成功。
- 真实工具循环：`python check_loop.py "请查一下北京今天的天气，并把带伞加入待办"`，模型依次调用 `weather` 和 `todo`，trace 记录两条，待办写入临时会话。
- 命令行入口冒烟：`printf '/help\n/quit\n' | python main.py` 正常启动、显示帮助并退出。
- 8 个验收场景均已在 `tests/test_scenarios.py` 中有独立自动化测试。

## 五、未实现范围（按最小可用原则）

登录注册、多用户权限、真实搜索/天气接口、网页界面、云部署、Docker、数据库、监控告警、向量检索/RAG、多层摘要、长期记忆、精确 tokenizer 统计、压力测试。
