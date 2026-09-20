# MM-RAG-Agent 项目完整学习文档

> 一个基于 **LangChain 1.x** 的多模态检索增强生成（Multi-Modal RAG）智能问答系统  
> 支持文档问答、图像问答、图文混合问答，Agent 自主决策检索

---

## 📑 目录

1. [项目整体架构](#1-项目整体架构)
2. [核心概念速通](#2-核心概念速通)
3. [目录结构与各模块职责](#3-目录结构与各模块职责)
4. [模块详解（按数据流顺序）](#4-模块详解按数据流顺序)
5. [RAG 完整流程（数据是怎么流的）](#5-rag-完整流程数据是怎么流的)
6. [多模态如何工作（图片怎么被理解的）](#6-多模态如何工作图片怎么被理解的)
7. [Agent 智能决策机制](#7-agent-智能决策机制)
8. [双模型协作方案（DeepSeek + Qwen-VL）](#8-双模型协作方案deepseek--qwen-vl)
9. [环境准备与运行](#9-环境准备与运行)
10. [从零搭建一个最小可运行的 RAG](#10-从零搭建一个最小可运行的-rag)
11. [常见问题与扩展方向](#11-常见问题与扩展方向)

---

## 1. 项目整体架构

### 1.1 一句话概括

```
用户问题（文字/图片）
       │
       ▼
┌──────────────────────────────────────────────────┐
│              Agent（智能决策大脑）                 │
│     决定要不要检索 / 要不要看图 / 怎么回答          │
└──────────────────────────────────────────────────┘
       │                            │
       │ 检索                        │ 看图
       ▼                            ▼
┌──────────────────┐          ┌──────────────────┐
│   RAG 检索链路    │          │  Qwen-VL 视觉链路 │
│  文档→切分→向量   │          │   图片 → 描述      │
│  →Chroma→Top-K  │          │   (文字化)        │
└──────────────────┘          └──────────────────┘
       │                            │
       └────────────┬───────────────┘
                    ▼
              DeepSeek 推理
              生成最终回答
```

### 1.2 两条数据流

| 链路 | 入口 | 中间处理 | 出口 |
|------|------|----------|------|
| **RAG 检索链路**（offline 入库） | PDF/Word/TXT | 解析 → 切分 → Embedding | 存入 Chroma |
| **RAG 检索链路**（online 提问） | 用户问题 | Embedding → 相似度检索 | Top-K 文档片段 |
| **多模态链路** | 用户上传图片 | base64 → Qwen-VL | 图片描述文字 |
| **Agent 链路** | 用户问题 | LangChain Agent 自主决策 | 调工具 → 整理 → 输出 |

### 1.3 设计原则

- **模块解耦**：每个模块只做一件事，通过函数接口串联
- **策略模式**：不同文件格式用不同解析器，统一入口 `parse_file()`
- **单例模式**：Embedding 模型加载一次，全进程复用
- **工具化**：检索能力被包装成 `document_search` 工具给 Agent 调用

---

## 2. 核心概念速通

如果你之前没接触过 RAG，这一节是必备基础。

### 2.1 什么是 Embedding（向量化）

**核心思想**：把一段文字变成一串数字（向量），让语义相近的文字在向量空间里也"靠近"。

```python
"苹果是水果"     →  [0.12, -0.34, 0.78, ..., 0.45]   # 512 维
"香蕉是水果"     →  [0.11, -0.30, 0.75, ..., 0.43]   # 相似 → 距离近
"飞机很快"       →  [-0.56, 0.78, -0.21, ..., 0.12]  # 不相似 → 距离远
```

**余弦相似度** = 两个向量的夹角余弦，范围 [-1, 1]，越接近 1 越相似。

> 本项目用 **`BAAI/bge-small-zh-v1.5`**：中文效果好、模型小（~100MB）、本地推理无需联网。

### 2.2 什么是向量数据库

传统数据库按"关键词"查，向量数据库按"语义相似度"查。

| 数据库 | 查询方式 | 例子 |
|--------|---------|------|
| MySQL | `WHERE title LIKE '%苹果%'` | 只能查到包含"苹果"字样的 |
| Chroma（向量库） | `similarity_search("哪种水果红色")` | 查到"苹果是红色水果..." |

### 2.3 什么是 RAG（检索增强生成）

**问题**：LLM 的知识截止 + 不懂私有文档  
**解决**：提问时先去文档库里检索相关内容，把检索结果连同问题一起喂给 LLM，让 LLM 基于"参考资料"回答。

```
用户问："公司年假怎么规定？"
   ↓
检索器：从文档库找 Top-3 相关段落
   ↓
Prompt：基于以下参考资料回答用户问题。
       参考资料 1：...年假规定...
       参考资料 2：...假期管理...
       用户问题：公司年假怎么规定？
   ↓
LLM：参考资料 1 提到年假为 5-15 天...
```

### 2.4 什么是 Agent

Agent = LLM + 工具 + 自主决策

普通 RAG：每条问题都强制检索  
Agent 化 RAG：**LLM 自己决定要不要检索**（闲聊不需要检索，问文档相关才检索）

```
"你好"     → Agent 决定：不检索，直接回答
"年假几天" → Agent 决定：检索文档，再回答
"你是谁"   → Agent 决定：不检索，直接回答
```

---

## 3. 目录结构与各模块职责

```
MM-RAG-Agent/
├── app.py                    # 主程序（命令行交互入口）
├── requirements.txt          # 依赖清单
├── .env.example              # 环境变量模板
├── README.md
│
├── core/                     # 核心模块（业务逻辑全部在这里）
│   ├── document.py           # 文档解析：PDF/Word/TXT → 纯文本
│   ├── splitter.py           # 文本切分：长文 → 500 字/段的小段
│   ├── embedding.py          # 向量化：文本 → 512 维向量（BGE-small-zh）
│   ├── vector_store.py       # 向量数据库：Chroma 存取与检索
│   ├── llm.py                # LLM 封装：DeepSeek（文本）+ Qwen-VL（多模态）
│   ├── vision.py             # 多模态：Qwen-VL 看图 → 描述文字
│   └── agent.py              # Agent 大脑：LangChain 1.x create_agent
│
├── data/                     # 数据目录
│   ├── raw/                  # 原始文档
│   └── vector_store/         # Chroma 持久化目录
│
├── .cache/                   # 模型缓存（HuggingFace 下载的模型）
└── docs/                     # 文档（你正在看的这份）
```

### 各模块一句话职责

| 模块 | 输入 | 输出 | 一句话职责 |
|------|------|------|----------|
| `document.py` | 文件路径 | 纯文本 | 把 PDF/Word/TXT 解析成字符串 |
| `splitter.py` | 长文本 | 文本段列表 | 把长文切成 500 字/段 |
| `embedding.py` | 文本 | 向量列表 | 用 BGE 模型把文本变成向量 |
| `vector_store.py` | 向量 + 元数据 / 问题 | Top-K 文档 | Chroma 存取 + 相似度检索 |
| `llm.py` | 提示词 | LLM 回复 | 封装 DeepSeek 和 Qwen-VL 的 API |
| `vision.py` | 图片路径 | 图片描述 | Qwen-VL 看图，返回文字描述 |
| `agent.py` | 用户问题 | 最终回答 | 智能决策，调度工具和模型 |

---

## 4. 模块详解（按数据流顺序）

### 4.1 `document.py`：文档解析

**作用**：把各种格式的文件统一解析成纯文本字符串。

**核心设计**：策略模式 + 统一入口

```python
parsers = {
    ".pdf":  parse_pdf,
    ".docx": parse_docx,
    ".txt":  parse_txt,
}
return parsers[ext](file_path)
```

**三个解析函数的实现要点**：

- `parse_pdf`：用 `pypdf` 的 `PdfReader`，逐页 `extract_text()`，用 `\n` 拼接
- `parse_docx`：用 `python-docx` 的 `Document`，遍历 `doc.paragraphs`，取出 `.text`
- `parse_txt`：直接 `open(..., encoding='utf-8')` 读取

**关键点**：
1. 用 `os.path.splitext()` 取扩展名，并 `.lower()` 防止 `.PDF` 不识别
2. 解析失败抛 `RuntimeError`，统一错误处理
3. TXT 一定要用 `utf-8`，否则中文乱码

### 4.2 `splitter.py`：文本切分

**为什么切？**
- Embedding 模型对**短文本**效果更好（512 token 内最佳）
- 长文本一次性向量化会"信息稀释"，检索不准
- 检索时只返回相关段落，减少 LLM 输入长度和费用

**核心代码**（LangChain 的 `RecursiveCharacterTextSplitter`）：

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # 每段目标长度
    chunk_overlap=50,     # 段间重叠
    separators=["\n\n", "\n", "。", "！", "？", " ", ""],
)
```

**关键设计**：

| 设计 | 作用 |
|------|------|
| `chunk_size=500` | 控制每段长度，BGE 模型友好尺寸 |
| `chunk_overlap=50` | 防止在句子中间切断，保留上下文连续性 |
| `separators` 顺序 | **优先按段落（`\n\n`）→ 句子（`。！？`）→ 字** 切，最大化保留语义 |

**例子**：
```
原文 1000 字
  → chunk_size=500, overlap=50
  → [段1: 1-500字] [段2: 451-950字] [段3: 901-1000字]
                                   ↑
                            重叠 50 字，避免断句
```

### 4.3 `embedding.py`：向量化

**作用**：用 BGE 模型把文本转成 512 维向量。

**关键设计**：

| 设计 | 作用 |
|------|------|
| **模型选择** `BAAI/bge-small-zh-v1.5` | 中文 SOTA，~100MB，CPU 可跑 |
| **单例模式** `_embedding_instance` | 模型加载一次（首次 ~10秒），后续直接复用 |
| `cache_folder` | 模型下载到本地，避免重复下载 |
| `device="cpu"` | 本项目默认 CPU，可改 `"cuda"` 加速 |
| `normalize_embeddings=True` | 输出归一化向量，余弦相似度 = 点积 |

**单例模式代码**：

```python
_embedding_instance = None

def get_embedding():
    global _embedding_instance
    if _embedding_instance is None:        # 第一次：加载模型
        _embedding_instance = HuggingFaceBgeEmbeddings(...)
    return _embedding_instance              # 之后：直接返回
```

**核心 API 区别**：
- `embed_query(text)`：单条查询向量
- `embed_documents(texts)`：批量文档向量

### 4.4 `vector_store.py`：向量数据库

**作用**：用 Chroma 存向量、查向量。

**核心概念**：
- **Collection（集合）**：类似 SQL 的"表"，不同知识库用不同 collection_name
- **持久化**：`persist_directory` 指定后，数据自动存盘，程序退出再开还在
- **相似度检索**：`similarity_search(query, k=3)` 返回 Top-3 最相似的文档

**核心代码**：

```python
vector_store = Chroma(
    collection_name="default",
    embedding_function=embeddings,    # 用哪个模型转向量
    persist_directory="./data/vector_store",
)

# 写入
vector_store.add_texts(texts=texts, metadatas=metadatas)

# 检索
docs = vector_store.similarity_search(query="...", k=3)
```

**返回的 Document 结构**：
```python
doc.page_content    # 文本内容
doc.metadata        # {"source": "doc.pdf", "page": 3, ...}
```

### 4.5 `llm.py`：模型封装

**作用**：把 DeepSeek 和 Qwen-VL 的 API 调用统一封装。

**关键技术**：DeepSeek 和 Qwen 都**兼容 OpenAI 协议**，所以可以用同一个 `ChatOpenAI` 类来调用不同的 `base_url`。

```python
# DeepSeek（文本）
ChatOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
    model="deepseek-chat",
)

# Qwen-VL（多模态）
ChatOpenAI(
    api_key=QWEN_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-vl-max-latest",
)
```

**调用方式**：

```python
result = llm.invoke("你好")              # 一次性返回
for chunk in llm.stream("讲个笑话"):       # 流式返回
    print(chunk.content, end="")
```

### 4.6 `vision.py`：多模态视觉

**作用**：用 Qwen-VL 把图片"翻译"成文字描述。

**核心流程**：
```
图片文件 → base64 编码 → 发送到 Qwen-VL → 返回文字描述
```

**核心代码**：

```python
# 1. 图片转 base64
with open(image_path, "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode("utf-8")

# 2. 用 OpenAI 协议调 Qwen-VL（DashScope 兼容模式）
response = client.chat.completions.create(
    model="qwen-vl-plus",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text",      "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
        ],
    }],
)
```

**图片路径提取** `extract_image_from_text`：

从用户输入的字符串里**正则提取** Windows 路径（`C:\...xxx.jpg` 或 `C:/...xxx.jpg`），支持扩展名：jpg/jpeg/png/gif/bmp/webp。

**示例**：
```python
输入: "帮我看看 C:\\photo.jpg 这张图"
输出: ("帮我看看 这张图", ["C:\\photo.jpg"])
```

### 4.7 `agent.py`：Agent 大脑

**作用**：用 LangChain 1.x 的 `create_agent` 创建一个能自主决策的 Agent。

**核心组件**：

1. **工具（Tool）**：`document_search` 函数——把 RAG 检索能力暴露给 Agent
2. **LLM**：DeepSeek 作为推理引擎
3. **System Prompt**：告诉 Agent 什么时候该用工具

**工具定义**（自动从函数签名和 docstring 生成）：

```python
def document_search(query: str) -> str:
    """
    在文档库里搜索相关内容
    当用户的问题涉及文档内容、知识查询、资料检索时使用此工具。
    """
    docs = similarity_search(query, k=3)
    # 把检索结果整理成带来源的文本返回
    ...
```

**Agent 创建**：

```python
agent = create_agent(
    model=get_llm(),              # DeepSeek
    tools=[document_search],      # 给 Agent 的工具箱
    system_prompt="你是一个智能助手。优先使用工具检索文档来回答用户的问题。",
)
```

**调用**：

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "公司年假几天？"}]
})
return result["messages"][-1].content
```

**带图片的对话** `chat_with_image`：

```python
def chat_with_image(user_input):
    # 1. 提取图片路径
    clean_text, image_paths = extract_image_from_text(user_input)
    # 2. Qwen-VL 看图
    descriptions = [get_image_description(p) for p in image_paths]
    # 3. 把图片描述拼到问题里
    combined = clean_text + "\n\n参考图片内容：\n" + "\n".join(descriptions)
    # 4. 走 Agent 流程（可能还会触发 RAG 检索）
    return chat(combined)
```

---

## 5. RAG 完整流程（数据是怎么流的）

### 5.1 离线入库流程（一次性）

```
PDF/Word/TXT 文件
   │
   │ parse_file()
   ▼
纯文本字符串（可能几万字）
   │
   │ split_text(chunk_size=500)
   ▼
文本段列表 ["段1", "段2", ..., "段N"]
   │
   │ get_embedding()（每段转一次向量）
   ▼
向量列表 [[0.1, 0.2, ...], ...]
   │
   │ add_documents()
   ▼
Chroma 向量库（持久化到 ./data/vector_store/）
```

**代码对应**（`app.py` 的 `add_file_to_kb` 函数）：

```python
def add_file_to_kb(file_path):
    text = parse_file(file_path)                  # 解析
    chunks = split_text(text)                     # 切分
    metadatas = [{"source": file_path} for _ in chunks]
    add_documents(chunks, metadatas)              # 入库（内部自动向量化）
```

### 5.2 在线问答流程（每次提问）

```
用户问题
   │
   ▼
┌─────────────────────────────────────┐
│        Agent（DeepSeek）             │
│  "这个问题需不需要检索文档？"         │
└─────────────────────────────────────┘
   │
   ├─ 不需要检索（闲聊）→ 直接用 LLM 回答
   │
   └─ 需要检索 → 调用 document_search(query) 工具
                    │
                    ▼
              similarity_search(query, k=3)
                    │
                    │ 问题 → Embedding → 向量
                    │
                    ▼
              与 Chroma 中所有向量算相似度
                    │
                    ▼
              排序，取 Top-3 最相似的段落
                    │
                    ▼
              工具返回：[1] ...  [2] ...  [3] ...
                    │
                    ▼
┌─────────────────────────────────────┐
│       Agent 把工具结果交给 LLM       │
│  Prompt: 基于以下参考资料回答问题：  │
│         [1] ...                      │
│         [2] ...                      │
│         问题: 用户原问题              │
└─────────────────────────────────────┘
   │
   ▼
最终回答
```

---

## 6. 多模态如何工作（图片怎么被理解的）

### 6.1 核心思路：把图片"翻译"成文字

LLM（DeepSeek）本身**不能看图片**，所以我们用 Qwen-VL 把图片"翻译"成文字描述，再把这段描述当作普通文字交给 DeepSeek 处理。

```
                    Qwen-VL（眼睛）
图片 ──────────────────────→ 文字描述
                          │
                          └──→ 拼到用户问题后面 → DeepSeek（大脑）→ 回答
```

### 6.2 完整代码流程

**入口**（`app.py` 选项 2）：

```python
# 1. 正则检测输入里有没有图片路径
image_match = re.search(r'([A-Za-z]:[\\/][^\s]+\.(?:jpg|png|...))', user_input)

# 2. 有图片 → 调用 Qwen-VL
if image_match and os.path.exists(image_match.group(1)):
    image_path = image_match.group(1)
    desc = get_image_description(image_path)   # Qwen-VL 看图

    # 3. 把图片描述拼到问题里
    question = user_input.replace(image_path, "")
    question = question + "\n\n图片内容：\n" + desc

# 4. 走 Agent 流程（带图片描述的问题）
answer = agent_chat(question)
```

### 6.3 多模态的局限

- ⚠️ **图片路径必须是本地文件**（不支持 URL）
- ⚠️ **图片内容只翻译一次**：Qwen-VL 看到啥就描述啥，LLM 是基于描述"二次理解"
- ⚠️ **描述质量上限 = Qwen-VL 能力上限**：选 `qwen-vl-plus` 或 `qwen-vl-max-latest`
- ✅ **优势**：用文字描述统一接入 LLM，**不依赖 LLM 本身的多模态能力**，兼容性最好

### 6.4 进阶：图文混合问答（同时检索文档 + 看图）

完整流程应该是：

```
用户: "参考 C:\doc.pdf 里的规定，告诉我这张截图里的报错怎么解决 C:\error.png"
                            │
                            ▼
       ┌────────────────────────────────────┐
       │ 1. 解析 doc.pdf → 切分 → 入库        │
       │ 2. Qwen-VL 看 error.png → 描述       │
       │ 3. 描述拼到问题里                    │
       │ 4. Agent 检索文档库 + 参考图片描述    │
       │ 5. DeepSeek 整合回答                 │
       └────────────────────────────────────┘
```

---

## 7. Agent 智能决策机制

### 7.1 为什么用 Agent 而不是"每问必检索"？

| 场景 | 普通 RAG | Agent |
|------|---------|-------|
| "你好" | 强制检索 → 浪费 token → 可能答非所问 | **不检索**，直接寒暄 |
| "年假几天" | 检索 → 回答 | 检索 → 回答 |
| "你是谁" | 检索 → 答非所问 | **不检索**，自我介绍 |
| "把上面那段话翻译成英文" | 检索 → 错误 | **不检索**，直接翻译 |

### 7.2 Agent 的工作循环（ReAct 模式）

```
用户问题
  ↓
LLM 思考："我需要查文档吗？"
  ↓
决策：调用 document_search(query)
  ↓
工具执行：返回 Top-3 文档片段
  ↓
LLM 思考："工具结果足够回答吗？"
  ↓
决策：输出最终答案
```

### 7.3 当前实现的局限

- 工具只有一个 `document_search`
- Agent 没有"多步推理"能力（查询 → 再查询 → 综合）
- 可以扩展：
  - 多个工具：网页搜索、计算器、数据库查询
  - 多轮检索：第一次检索后生成更精确的 query 再查
  - ReRank：用 rerank 模型对 Top-K 重排

---

## 8. 双模型协作方案（DeepSeek + Qwen-VL）

### 8.1 为什么需要两个模型？

| 模型 | 擅长 | 不擅长 |
|------|------|--------|
| **DeepSeek**（deepseek-chat） | 文本推理、中文对话、长上下文 | 不能看图 |
| **Qwen-VL**（qwen-vl-plus） | 看图、视觉问答、OCR | 纯文本推理贵且慢 |

### 8.2 协作方式：按任务类型路由

```
用户输入
   │
   ├─ 纯文字 ──────→ DeepSeek 直接处理
   │
   └─ 包含图片 ──→ Qwen-VL 看图 → 转文字描述
                           ↓
                       DeepSeek 处理（文字推理）
```

### 8.3 代码实现位置

- **Qwen-VL 调用**：`core/vision.py` 的 `get_image_description()`
- **DeepSeek 调用**：`core/agent.py` 的 `get_llm()` 和 `core/llm.py` 的 `get_deepseek_llm()`
- **路由逻辑**：`core/agent.py` 的 `chat_with_image()` + `app.py` 的正则检测

---

## 9. 环境准备与运行

### 9.1 安装依赖

```bash
cd F:\Python_object\MM-RAG-Agent
pip install -r requirements.txt
```

### 9.2 配置 API Key

复制 `.env.example` 为 `.env`，填入：

```env
# DeepSeek（注册地址：https://platform.deepseek.com）
DEEPSEEK_API_KEY=sk-xxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com

# 通义千问（注册地址：https://dashscope.console.aliyun.com）
QWEN_API_KEY=sk-xxxxxxxx
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Embedding 模型（本地，无需 Key）
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5

# 应用配置
VECTOR_STORE_PATH=./data/vector_store
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### 9.3 准备文档

把你的文档（PDF/Word/TXT）放到 `data/raw/` 下。

### 9.4 运行

```bash
python app.py
```

操作流程：
1. 选择 `1` → 输入文件路径 → 入库
2. 选择 `2` → 输入问题（可以是文字，也可以带图片路径）

---

## 10. 从零搭建一个最小可运行的 RAG

如果你想自己从头写一遍，按这个顺序来：

### Step 1：文档解析（30 行代码）
```python
from pypdf import PdfReader
def parse_pdf(path):
    return "\n".join(p.extract_text() for p in PdfReader(path).pages)
```

### Step 2：文本切分（10 行）
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)
```

### Step 3：向量化（5 行）
```python
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
emb = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectors = emb.embed_documents(chunks)
```

### Step 4：存到 Chroma（5 行）
```python
from langchain_chroma import Chroma
db = Chroma.from_texts(chunks, emb, persist_directory="./vs")
```

### Step 5：检索 + LLM 回答（10 行）
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(api_key="...", base_url="https://api.deepseek.com", model="deepseek-chat")

def qa(question):
    docs = db.similarity_search(question, k=3)
    context = "\n".join(d.page_content for d in docs)
    prompt = f"基于以下资料回答问题：\n{context}\n\n问题：{question}"
    return llm.invoke(prompt).content
```

**总共 60 行代码**，一个最简 RAG 系统就跑起来了。

---

## 11. 常见问题与扩展方向

### 11.1 常见问题

**Q1：Embedding 模型下载慢怎么办？**
- 首次会从 HuggingFace 下载 ~100MB，可设置 `HF_ENDPOINT=https://hf-mirror.com` 走国内镜像
- 或手动下载放到 `cache_folder` 目录

**Q2：检索结果不相关？**
- 调小 `chunk_size`（如 300）让段落更聚焦
- 调大 `k` 值（如 5）多返回几条
- 加 ReRank 模型（BGE-reranker）对 Top-K 重排

**Q3：回答幻觉严重？**
- 在 Prompt 里强调"如果资料里没有就说不知道"
- 降低 `temperature=0`
- 让 LLM 引用来源（"答案来自 [1]"）

**Q4：图片理解不准？**
- 升级 `qwen-vl-max-latest`（更强但更贵）
- 自定义 prompt（"请详细描述这张图里的文字、表格、数据"）

### 11.2 扩展方向

| 方向 | 难度 | 价值 |
|------|------|------|
| **Web 前端**（Streamlit/Gradio） | ⭐ | 上传文件可视化、对话界面 |
| **多文档管理**（Collection 隔离） | ⭐ | 不同部门不同知识库 |
| **混合检索**（BM25 + 向量） | ⭐⭐ | 解决专有名词检索不准 |
| **ReRank 重排** | ⭐⭐ | 检索质量提升 10-20% |
| **多轮对话记忆** | ⭐⭐ | Agent 加 `Memory` |
| **LangGraph 状态机** | ⭐⭐⭐ | 可视化 Agent 决策流程 |
| **RAG 评估**（RAGAS） | ⭐⭐⭐ | 量化评估检索和生成质量 |
| **支持 Excel/PPT** | ⭐ | 扩展 `document.py` |

### 11.3 推荐学习路径

1. ✅ 先跑通当前 demo（能提问、能检索）
2. 📖 读 LangChain 官方文档的 [RAG tutorial](https://python.langchain.com/docs/tutorials/rag/)
3. 📖 读 LangChain [Agents 文档](https://python.langchain.com/docs/tutorials/agents/)
4. 🔧 加 Streamlit 前端
5. 🔧 加 ReRank 提升检索质量
6. 🚀 接入企业微信/钉钉，做成真正的内部问答机器人

---

## 📚 参考资料

- [LangChain 官方文档](https://python.langchain.com/)
- [LangChain 1.x Agents](https://langchain-ai.github.io/langgraph/)
- [Chroma 向量库](https://docs.trychroma.com/)
- [BGE 中文 Embedding](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- [DeepSeek API](https://platform.deepseek.com/docs)
- [Qwen-VL API](https://help.aliyun.com/zh/model-studio/developer-reference/use-qwen-vl-by-api)

---

> 📝 **最后**：本项目的精髓是**模块化 + 数据流清晰**。每个文件只做一件事，组合起来就是一个完整的多模态 RAG 系统。建议你先 `python app.py` 跑通，再回过头逐文件精读。
