# MM-RAG-Agent：多模态检索增强生成 Agent

> 基于 LangChain 的多模态智能问答系统，支持文档问答、图像问答、图文混合问答。

## ✨ 功能特性

- 📚 **文档问答**：上传 PDF/Word，问它文档里的内容
- 🖼️ **图像问答**：上传图片，问图片里的内容
- 🔀 **图文混合**：同时使用文档和图片回答问题
- 🤖 **Agent 智能决策**：自动判断用什么工具回答

## 🛠️ 技术栈

- **LLM**：DeepSeek（文本）、Qwen-VL（图像）
- **Agent**：LangChain
- **向量库**：Chroma
- **Embedding**：BGE-small-zh
- **前端**：Streamlit

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```
