"""
把 mcp_server.py 里的四个核心能力转成 LangChain 工具。

为什么不在 agent.py 里直接 @tool：
- 让"能力定义"（mcp_server.py 的纯函数）与"协议/框架适配"（这里）分开
- 同一个纯函数既可以被 MCP Client 调用，也可以被普通 LangChain Agent 调用
- Agent 不需要装 MCP 依赖也能用这些工具，保证旧功能零破坏

设计要点：
- 用 _safe 包一层：异常兜底，工具永远不把 traceback 抛给 LLM
  （document_search 用的是 agent.resilient_tool，两者约定一致：
   Schema 由 @tool 生成的 JSON Schema 保证，超时由底层 API 的 timeout 控制）
- 写操作（入库/记忆）返回结构化结果；读操作失败返回可读错误文本
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable, List

from langchain_core.tools import tool

try:
    from ..mcp_server import (
        forget_fact as _forget_fact,
        get_user_profile as _get_user_profile,
        get_weather as _get_weather,
        ingest_document as _ingest_document,
        knowledge_search as _knowledge_search,
        remember_fact as _remember_fact,
    )
except ImportError:
    from mcp_server import (
        forget_fact as _forget_fact,
        get_user_profile as _get_user_profile,
        get_weather as _get_weather,
        ingest_document as _ingest_document,
        knowledge_search as _knowledge_search,
        remember_fact as _remember_fact,
    )

logger = logging.getLogger(__name__)

MCP_TOOL_VERSION = "v1"

# 是否把"写操作"工具（入库/写记忆/删记忆）暴露给模型。
# 默认关闭：生产环境应先做人工确认/审计，再开放给 LLM 自主调用。
ENABLE_WRITE_TOOLS = os.getenv("ENABLE_MCP_WRITE_TOOLS", "0").strip() not in ("0", "false", "False", "no")


def _safe(name: str, fn: Callable[..., str]) -> Callable[..., str]:
    """统一异常兜底：不让工具原始异常污染模型上下文。"""
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            logger.exception("[mcp_tool:%s] 执行失败", name)
            return f"工具 {name} 执行失败：{type(e).__name__}。请说明该信息暂不可用。"
    wrapper.__name__ = name
    wrapper.__doc__ = fn.__doc__
    return wrapper


# ============================
# 只读工具（默认全部暴露给 Agent）
# ============================

@tool
def knowledge_search(query: str, k: int = 3) -> str:
    """检索本地知识库中的相关文档片段。

    当用户问题涉及公司制度、文档流程、日期、金额、内部规定等知识查询时使用。
    """
    return _safe("knowledge_search", _knowledge_search)(query, k)


@tool
def get_user_profile(namespace: str = "default", query: str = "用户偏好 基本信息") -> str:
    """查看用户的长期记忆/画像。namespace 传 user_id。

    当问题涉及"我以前说过什么""我的偏好/资料"时使用。
    """
    return _safe("get_user_profile", _get_user_profile)(namespace, query)


@tool
def get_weather(city: str) -> str:
    """查询城市当前天气（只读、无需 Key）。

    当用户询问天气、温度、是否带伞等问题时使用。
    """
    return _safe("get_weather", _get_weather)(city)


# ============================
# 写工具（默认不暴露，需环境变量 ENABLE_MCP_WRITE_TOOLS=1）
# ============================

@tool
def ingest_document(file_path: str) -> str:
    """把本地 PDF/DOCX/TXT 文件解析、切分并入库。参数是文件的绝对路径。"""
    return _safe("ingest_document", _ingest_document)(file_path)


@tool
def remember_fact(content: str, namespace: str = "default", mem_type: str = "fact", importance: float = 0.7) -> str:
    """把用户明确表达的事实或偏好写入长期记忆。mem_type 可选 preference/fact/conclusion。"""
    return _safe("remember_fact", _remember_fact)(content, namespace, mem_type, importance)


@tool
def forget_fact(mem_id: str, namespace: str = "default") -> str:
    """按 mem_id 删除一条长期记忆。删除前应先调用 get_user_profile 确认 mem_id。"""
    return _safe("forget_fact", _forget_fact)(mem_id, namespace)


ALL_TOOLS = [knowledge_search, get_user_profile, get_weather, ingest_document, remember_fact, forget_fact]
READ_ONLY_TOOLS = [knowledge_search, get_user_profile, get_weather]
WRITE_TOOLS = [ingest_document, remember_fact, forget_fact]


def build_agent_tools(include_write_tools: bool | None = None) -> List[Any]:
    """构造交给 create_agent 的工具列表。

    默认只读三件套；ENABLE_MCP_WRITE_TOOLS=1 时才把写工具交给模型。
    """
    if include_write_tools is None:
        include_write_tools = ENABLE_WRITE_TOOLS
    tools = list(READ_ONLY_TOOLS)
    if include_write_tools:
        tools += WRITE_TOOLS
    logger.info("[mcp] 工具集版本=%s，工具=%s", MCP_TOOL_VERSION, [t.name for t in tools])
    return tools
