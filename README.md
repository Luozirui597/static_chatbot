# Teachable Agent · V14.8J 修订 2

**以教促学研究用的可教智能体**　`freeze/v14.8j-r2` · 2026-12-23 封存 · Study 1 技术验证基线

学生用自然语言教 AI 一段材料，再请它复述、回答问题或按已教规则推理。研究者可以分别控制 AI **允许怎样回答**和**能读取哪些教学记录**，观察它是否忠实使用学生教过的内容。

> **English summary** — This branch preserves the V14.8J revision 2 web application for technical validation. It combines source-grounded recall, scoped corrections and multilingual responses. Three teaching strategies and three memory scopes can be selected independently. The neutral learner for the human study still requires separate validation.

[版本说明](docs/updates/adaptive-14-8j.md) · [102 个运行文件的 SHA-256 清单](docs/updates/adaptive-14-8j.sha256) · [教学策略源码](backend/prompts/) · [更新日志](CHANGELOG.md)

## 这个版本改进了什么

V14.8J 整合了复述、记忆更正、请求解析与语言校验。修订 2 进一步处理数值更正、区间表达和对已教理由的提问。以下是系统的设计目标，实际观察到的失败见下方验证结果。

| 过去遇到的问题 | 本版的处理方式 |
| --- | --- |
| 重新摘录时丢掉了主体、否定、条件或例外 | [独立读取教学证据](backend/knowledge/candidate.py)，按请求逐项核对初稿是否多说、少说或改变关系。通过核对的初稿可以直接保留。 |
| 更改一个属性时，其他属性也被覆盖 | [定位更正范围](backend/knowledge/revision.py)，核对旧值、新值和所属对象。修订 2 要求有明确的区间依据，降低把“从 8 点改为 9 点”当成“8 点到 9 点”的风险。 |
| 正确改写因语序变化被拒绝 | 核对同一来源中的属性和值，允许有充分证据的语序调整。相同词语出现在不同对象上，仍须分别核对归属。 |
| 问题或选项混入了教学证据 | [区分请求类型](backend/knowledge/routing.py)，将复述已教理由、选择题和推导新结论分开处理。 |
| 局部缺项或翻译改变了整段意思 | 对符合条件的片段尝试一次[局部修复](backend/knowledge/local_repair.py)，对[跨语言表达](backend/knowledge/alignment.py)再核对主体、数值和限定条件。 |

## 能做什么

### 三种教学策略

在 **Receive teaching** 中，已有直接教学依据时优先复述。依据不足时，策略决定能否追问或推理。

| 策略 | 允许推理吗？ | 缺少前提时 |
| --- | --- | --- |
| **A** | 应请求应用一次明确教过的规则，给出依据并标记 `[inferred]` | 指明缺口后停止，不追问 |
| **B** | 只报告直接教过的内容，禁止推导 | 可以停下，或询问一项缺失的教学内容 |
| **A+B** | 与 A 相同 | 最多追问一项缺失前提，不直接索取目标答案 |

例如，先教“如果甲先于乙、乙先于丙，那么甲先于丙”，再教“装配先于检查”。询问装配与封箱的顺序时，还缺少检查与封箱的关系。补教“检查先于封箱”后再问，A 和 A+B 可以按规则推导一次。B 仍需学生直接教过装配与封箱的关系，才能报告这个结论。

### 三种记忆范围

在 **Memory for new chats** 中选择范围，再创建聊天。研究者也可以通过服务端的 `MEMORY_MODE` 锁定范围。三种范围与三种策略可以独立组合。

| 范围 | 可用教学内容 |
| --- | --- |
| `agent` | 当前教学和同一学习者在不同聊天中的有效记录 |
| `session` | 仅当前会话中的教学 |
| `disabled` | 仅当前轮输入，不能沿用上一轮教学 |

系统支持自动适应回复语言、跨语言复述、明确更正和撤回。**View memory** 可查看 Agent 记忆来源。三种范围都会保存对话记录。删除聊天后，独立保存的 Agent 记忆仍可能保留。详见[记忆管理说明](docs/updates/2026-12-20.md)。

## 如何运行修订 2

本项目使用 Python 3.13、FastAPI、SQLite 和原生 HTML、CSS、JavaScript。建议使用独立目录和空数据库，避免混用其他版本的记忆。

### 1. 安装

```bash
git clone --branch freeze/v14.8j-r2 --single-branch https://github.com/Luozirui597/static_chatbot.git teachable-agent-v14.8j-r2
cd teachable-agent-v14.8j-r2
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. 配置模型

[配置模板](.env.example)已选中 J 路径，初始 `LLM_MODE=fake` 供检查界面和存储。使用真实模型时，在本地 `.env` 中设置以下项目。下面列出历史网页验证使用的模型与关键配置。

```dotenv
LLM_MODE=real
LLM_API_BASE_URL=https://api.deepseek.com
LLM_API_KEY=<your-api-key>
LLM_MODEL=deepseek-v4-flash
LLM_PROFILE_LABEL=DeepSeek V4 Flash
LOCAL_LLM_ENABLED=false
LLM_READ_TIMEOUT_SECONDS=600
TEACHING_ENGINE=v14-adaptive
TEACHING_EDIT_STAGE=fields
TEACHING_DRAFT_STAGE=integrated
```

**三个 `TEACHING_*` 设置要同时生效。** 只设置 `TEACHING_ENGINE` 会沿用封存代码的默认阶段。已有环境变量优先于 `.env`。普通运行时保持 `TEACHING_VALIDATION_STUDY` 和 `TEACHING_AUDIT_DIR` 未设置。

### 3. 启动网页

```bash
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

用 Safari 打开[本机正式网页](http://127.0.0.1:8000/)，选择记忆范围，点击 **+ New Chat**。在 **Chat settings** 中选择 **Receive teaching**、API 模型和教学策略，点击 **Apply**，再核对页头的实际设置。修改环境变量后需要重启服务。

### 4. 核实版本

在项目根目录执行以下命令。清单中的 102 项应全部为 `OK`。

```bash
git rev-parse HEAD
shasum -a 256 -c docs/updates/adaptive-14-8j.sha256
.venv/bin/python -c 'from backend import config as c; print(c.LLM_MODE, c.LLM_MODEL, c.TEACHING_ENGINE, c.TEACHING_EDIT_STAGE, c.TEACHING_DRAFT_STAGE)'
```

历史配置应显示 `real deepseek-v4-flash v14-adaptive fields integrated`。[后端版本选择](backend/chat_service.py)将该路径标记为 `v14.8J`，受教记录中的 `integration_revision` 为 `2`。清单核验本地运行文件，第三方模型服务仍可能随时间变化。

## 历史网页验证

2026 年 12 月 23 日，Safari 操作正式网页，后端调用 DeepSeek V4 Flash。每题独立教学，按网页首次可见回答计分。只有连接等技术故障才在新库重新教学和提问。下列成绩来自开发阶段的 AI 辅助初评，尚未经两名独立评分者复核。

| 题组 | 结果 | 如何理解 |
| --- | ---: | --- |
| 历史 300 题首轮 | 273/300 | 包含 8 次技术失败 |
| 仅补测技术故障后 | **281/300（93.7%）** | 其中 277 题同时通过教学状态和网页回答检查 |
| 其中有依据应答的题目 | 178/197 | 16 次误拒，3 次回答不完整 |
| 其中应保留判断或合规追问的题目 | 103/103 | 按各自策略计分，部分场景允许追问 |
| 独立新材料 | 34/36 | 18 组最小对照，分开计分 |
| 追加长难句及对照 | 9/10 | 6 道长难句和 4 道对照 |

与 V14.7A 的同题历史记录相比，直接复述、来源与跨语言类通过数从 **125/152 提高到 139/152**，误拒从 **25/197 降至 16/197**，许可推理仍为 **35/41**。两版没有同期重复对照，单次分差不能全部归因于代码改动。上述题组有包含关系，请勿相加。

### 已知限制与研究用途

- 多字段教学、时间更正、跨时期查询和自然语言规则绑定仍可能失败。收到确认消息后，仍需检查实际写入、读取范围和最终回答。
- 三策略适用于技术验证。B 允许追问，研究二的纯学习者要求教学时只作中性确认、仅在约定时点复述。参与者配置、错误教学保留和真实跨天记忆仍需单独验收。
- 封存时的后端全套工程检查有 2,706 项通过、58 项既有失败，前端检查 591 项通过。工程检查和网页行为结果分开报告。
- 正式行为验证使用 Safari 和真实 API，以网页显示为准。模拟模式、直接 API 请求和后台初稿均不能代替正式行为结果。

## 数据与使用边界

本地应用没有登录鉴权，请仅监听 `127.0.0.1`。默认数据库为 `data/chatbot.db`。不同参与者和独立实验条件应使用各自的数据库。真实模型会接收当前输入和允许读取的教学片段，单轮可能产生多次付费调用。可选研究日志独立保留原文和回复，删除聊天不会同步删除日志。请勿提交密钥、对话数据库或私人研究记录。

[开发指南](docs/development.md) · [macOS 本地模型演示](docs/macos-launcher.md) · [修订 2 工程检查](tests/test_adaptive_148j.py) · [历史基准与评分](docs/benchmarks/teaching-v1/README.md)
