# MM-RAG-Agent：企业内部知识库智能问答系统

> 基于 **LangChain 1.x** 的多模态检索增强生成（Multi-Modal RAG）Agent
> 支持文档问答、图像问答、图文混合问答、长期记忆、MCP 工具与 Web 可视化管理。

## ✨ 功能特性

- 📚 **文档问答**：上传 PDF / DOCX / TXT，基于本地知识库回答
- 🖼️ **图像问答**：Qwen-VL 看图，支持 describe / OCR / 表格 / 图表任务路由
- 🔀 **图文混合问答**：视觉描述与文字问题融合后检索并回答
- 🤖 **LangChain Agent 自主决策**：自动判断是否检索、查记忆或查天气
- 🧠 **分层记忆**：SQLite 检查点持久化会话，SQLite + Chroma 存储长期偏好
- 🛡️ **执行保护**：Middleware 限制模型/工具调用次数，失败重试，上下文压缩
- 🔌 **MCP 工具层**：知识库检索、文件入库、用户画像、记忆读写、天气查询
- 🖥️ **Web 管理界面**：上传文档、管理知识库、查看/删除记忆、多轮聊天

---

## 🛠️ 技术栈

| 层次 | 技术 |
|---|---|
| Agent | LangChain 1.x `create_agent`、LangGraph Checkpointer |
| 文本模型 | DeepSeek |
| 视觉模型 | Qwen-VL |
| Embedding | BAAI/bge-small-zh-v1.5 |
| 向量库 | Chroma |
| 结构化存储 | SQLite |
| MCP | FastMCP（stdio Server）+ LangChain 工具适配层 |
| Web | Streamlit |

## 📁 项目结构

```text
MM-RAG-Agent/
├── app.py                 # 控制台入口
├── web_app.py             # Streamlit Web 入口
├── mcp_server.py          # MCP Server（stdio）
├── core/
│   ├── agent.py           # Agent 主体、工具编排、Middleware
│   ├── prompts.py         # 版本化 Prompt 管理
│   ├── mcp_tools.py       # MCP 能力的 LangChain 工具适配
│   ├── memory.py          # 长期记忆：SQLite + Chroma
│   ├── vector_store.py    # 向量库存取、检索、删除与统计
│   ├── document.py        # PDF / DOCX / TXT 解析
│   ├── splitter.py        # 文本切分
│   ├── embedding.py       # BGE 向量化
│   ├── llm.py             # 模型封装
│   └── vision.py          # Qwen-VL 视觉理解
├── docs/
│   ├── LEARN_MM_RAG_AGENT.md       # 完整学习文档
│   └── AI_AGENT_INTERVIEW_QA.md    # Agent 面试问答
├── data/                  # 本地数据，不上传
├── .env.example           # 环境变量模板
└── requirements.txt
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
cd F:\Python_object\MM-RAG-Agent
pip install -r requirements.txt
```
<<<<<<< HEAD

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入真实 Key：

```env
DEEPSEEK_API_KEY=your_key
DEEPSEEK_BASE_URL=https://api.deepseek.com

QWEN_API_KEY=your_key
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

常用可选配置：

```env
PROMPT_VERSION=v2
USE_LLM_MEMORY_EXTRACT=1
ENABLE_MCP_WRITE_TOOLS=0
MAX_MODEL_CALLS=8
MAX_TOOL_CALLS=8
```

> `ENABLE_MCP_WRITE_TOOLS=0` 时，Agent 只能调用只读工具；文件入库和记忆删除建议通过 Web 界面人工操作。

### 3. 启动 Web 界面（推荐）

```bash
streamlit run web_app.py
```

打开 <http://localhost:8501>。

Web 界面支持：

- 上传文档并入库
- 查看知识库分块并删除单块/整份文件
- 图文问答与多轮对话
- 查看、删除长期记忆
- 新建会话、切换用户

### 4. 启动控制台版

```bash
python app.py
```

---

## 🔌 MCP Server

正常聊天**不需要**启动 MCP Server；只有外部 MCP 客户端要连接时才运行：

```bash
python mcp_server.py
```

它以 stdio 模式运行，终端不显示网页地址属于正常现象。

暴露的工具：

- `knowledge_search`：知识库检索
- `ingest_document`：文件解析入库
- `get_user_profile`：查看长期记忆画像
- `remember_fact` / `forget_fact`：写入 / 删除长期记忆
- `get_weather`：天气查询（只读）

---

## 📚 学习文档

- [完整学习文档](docs/LEARN_MM_RAG_AGENT.md)
- [AI Agent 面试问答](docs/AI_AGENT_INTERVIEW_QA.md)

建议先看第 13 章记忆与可靠性设计，再看第 14 章 Prompt 工程与 MCP 实现。

---

> 注意：`.env`、`data/`、`.cache/` 不会上传；请不要把真实 API Key 提交到仓库。
