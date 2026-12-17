"""
Agent 模块 - 智能决策大脑（LangChain 1.x）

职责：
- 接收用户问题
- 决定要不要调用工具
- 整理工具结果，生成最终回答

记忆相关的分工：
- 工作记忆 / 情景记忆 → checkpointer（LangGraph SqliteSaver，按 thread_id 持久化）
- 语义记忆（长期）    → core/memory.py（SQLite + Chroma）
- 上下文膨胀控制      → SummarizationMiddleware（滚动摘要）

API：from langchain.agents import create_agent（LangChain 1.x）
"""
import os
import io
import sys
import time
import json
import inspect
import logging
import functools
import sqlite3
from typing import Callable, Any, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import HumanMessage

from langchain_deepseek import ChatDeepSeek
from langchain_core.exceptions import (
    ModelRateLimitError,       # 429 限流
    ModelConnectionError,      # 连接失败
    ModelTimeoutError,         # 超时
    ModelInvalidRequestError,  # 4xx 参数错误
    ModelError,                # 模型侧其他错误
    ModelAuthenticationError,  # 401 Key 错误
)

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

try:
    from .vector_store import similarity_search
    from .memory import build_memory_context, extract_and_store
    from .prompts import get_system_prompt, get_system_prompt_version
    from .mcp_tools import build_agent_tools, MCP_TOOL_VERSION
except ImportError:
    from vector_store import similarity_search
    from memory import build_memory_context, extract_and_store
    from prompts import get_system_prompt, get_system_prompt_version
    from mcp_tools import build_agent_tools, MCP_TOOL_VERSION

# 加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)


# ============================
# 第 1 段：配置
# ============================

# 工具超时配置（秒）
TOOL_TIMEOUT = 15

# 检查点（会话状态）存储位置
CHECKPOINT_DIR = os.getenv("MEMORY_DIR", os.path.join("data", "memory"))
CHECKPOINT_DB = os.path.join(CHECKPOINT_DIR, "checkpoints.sqlite3")

# 单个 run 内允许的最大模型调用轮数（步数上限）
MAX_MODEL_CALLS = int(os.getenv("MAX_MODEL_CALLS", "8"))

# 单个 run 内允许的最大工具调用次数
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "8"))

# 上下文超过多少 token 触发摘要
SUMMARY_TRIGGER_TOKENS = int(os.getenv("SUMMARY_TRIGGER_TOKENS", "6000"))

# 摘要后保留的最近消息条数
SUMMARY_KEEP_MESSAGES = int(os.getenv("SUMMARY_KEEP_MESSAGES", "10"))


# ============================
# 第 2 段：工具容错包装器
# ============================

class ToolError(Exception):
    """工具执行失败（携带可恢复性标记）"""

    def __init__(self, message: str, recoverable: bool = True):
        super().__init__(message)
        self.recoverable = recoverable


def resilient_tool(func: Callable) -> Callable:
    """工具容错装饰器（3 层防护）

    1. Schema 校验：入参类型/必填项检查
    2. 超时保护：防止下游服务卡死拖垮 Agent
    3. 异常兜底：捕获所有异常，转成 LLM 能读懂的错误文本

    关键设计：工具永远不向外抛异常。
    因为 Agent 遇到工具异常时，默认会把 traceback 塞进 context，
    既浪费 token，又可能让 LLM 放弃或把异常文本当成指令。
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> str:
        tool_name = func.__name__

        # ---------- 防护 1：Schema 校验 ----------
        try:
            sig = inspect.signature(func)
            sig.bind(*args, **kwargs)  # 绑定失败会抛 TypeError
        except TypeError as e:
            logger.warning("[%s] 参数校验失败: %s", tool_name, e)
            return f"工具 {tool_name} 调用参数不合法，已跳过。请基于已有信息回答。"

        # ---------- 防护 2：超时保护 ----------
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(func, *args, **kwargs)
            try:
                result = future.result(timeout=TOOL_TIMEOUT)
            except FuturesTimeoutError:
                future.cancel()
                logger.warning("[%s] 超时（>%ss）", tool_name, TOOL_TIMEOUT)
                # 关键：必须 wait=False，否则退出会阻塞等待超时线程结束
                pool.shutdown(wait=False, cancel_futures=True)
                return (
                    f"工具 {tool_name} 执行超时（超过 {TOOL_TIMEOUT} 秒），"
                    f"请基于已有信息回答，并提示用户稍后重试。"
                )
        except Exception as e:
            # ---------- 防护 3：异常兜底 ----------
            logger.exception("[%s] 执行异常: %s", tool_name, e)
            pool.shutdown(wait=False, cancel_futures=True)
            return (
                f"工具 {tool_name} 执行失败：{type(e).__name__}。"
                f"请基于已有信息回答，并说明该信息暂不可用。"
            )
        else:
            pool.shutdown(wait=False)

        return result

    return wrapper


# ============================
# 第 3 段：定义工具
# ============================

@resilient_tool
def document_search(query: str) -> str:
    """在文档库里搜索相关内容

    当用户的问题涉及文档内容、知识查询、资料检索时使用此工具。
    如果什么都没有搜到，说明知识库里没有这个信息，请不要重复用同样的词再搜。

    参数：
        query: 用户的问题（一个字符串）

    返回：
        拼接好的文本（包含来源）
    """
    docs = similarity_search(query, k=3)

    if not docs:
        return "知识库中没有检索到相关内容。请换一个角度提问，或直接说明无法回答。"

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        results.append(f"[{i}] (来源: {source})\n{doc.page_content}")

    return "\n\n".join(results)


# ============================
# 第 4 段：LLM
# ============================

def get_llm():
    """获取 DeepSeek LLM（带超时；重试交给 ModelRetryMiddleware）"""
    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0,
        timeout=30,      # 单次请求最长 30s
        max_retries=2,   # SDK 层重试
    )


# ============================
# 第 5 段：检查点（工作记忆 + 情景记忆）
# ============================

_checkpointer = None
_checkpoint_conn: Optional[sqlite3.Connection] = None


def get_checkpointer():
    """获取 SQLite 持久化 checkpointer（单例）。

    checkpointer 负责两件事：
    - 工作记忆：当前会话的上下文
    - 情景记忆：完整对话日志，关掉程序也不丢

    注意 check_same_thread=False：Agent 的工具可能在线程池里执行。
    """
    global _checkpointer, _checkpoint_conn
    if _checkpointer is None:
        from langgraph.checkpoint.sqlite import SqliteSaver

        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        _checkpoint_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
        _checkpointer = SqliteSaver(_checkpoint_conn)
        _checkpointer.setup()  # 建 checkpoints / writes 两张表
        logger.info("检查点数据库：%s", CHECKPOINT_DB)
    return _checkpointer


# ============================
# 第 6 段：创建 Agent
# ============================

_agent = None

# System Prompt 已统一收口到 core/prompts.py 做版本管理（v1 旧版 / v2 结构化版）。
# 这里只做别名兼容：老代码如引用 agent.SYSTEM_PROMPT 仍可拿到当前生效版本。
SYSTEM_PROMPT = get_system_prompt()
SYSTEM_PROMPT_VERSION = get_system_prompt_version()


def get_agent():
    """单例创建 Agent（LangChain 1.x create_agent）"""
    global _agent
    if _agent is None:
        middleware = [
            # 模型调用重试：限流 / 超时 / 连接失败时指数退避重试
            ModelRetryMiddleware(
                max_retries=3,
                retry_on=(
                    ModelRateLimitError,
                    ModelTimeoutError,
                    ModelConnectionError,
                ),
                on_failure="error",  # 重试耗尽后抛给 chat() 的兜底逻辑
            ),
            # 步数上限：防止无限循环烧算力（由执行器强制，不靠模型自觉）
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
            # 工具调用上限：单个工具在一个 run 内最多调几次
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end"),
            # 上下文膨胀控制：超阈值时把早期消息压成摘要
            SummarizationMiddleware(
                model=get_llm(),
                trigger=("tokens", SUMMARY_TRIGGER_TOKENS),
                keep=("messages", SUMMARY_KEEP_MESSAGES),
            ),
        ]

        # MCP 暴露的四个核心能力由 core/mcp_tools.py 转成 LangChain 工具；
        # 保留 document_search 兼容旧调用（知识库检索语义与 knowledge_search 相同）。
        agent_tools = build_agent_tools() + [document_search]

        _agent = create_agent(
            model=get_llm(),
            tools=agent_tools,
            system_prompt=SYSTEM_PROMPT,
            middleware=middleware,
            checkpointer=get_checkpointer(),  # ← 工作记忆 + 情景记忆
        )
    return _agent


# ============================
# 第 7 段：对话入口
# ============================

def chat(
    user_input: str,
    session_id: str = "default",
    user_id: str = "default",
    use_memory: bool = True,
) -> str:
    """和 Agent 对话（含记忆读写与最终兜底）

    参数：
        user_input: 用户输入
        session_id: 会话 ID（决定工作记忆 / 情景记忆的范围）
        user_id:    用户 ID（决定长期记忆的隔离域）
        use_memory: 是否启用记忆

    返回：
        Agent 的最终回答
    """
    agent = get_agent()

    # ---------- 1. 读取长期记忆，注入上下文 ----------
    memory_block = ""
    if use_memory:
        try:
            memory_block = build_memory_context(user_input, namespace=user_id)
        except Exception as e:
            # 记忆失败绝不影响主流程
            logger.warning("记忆检索失败（已忽略）：%s", e)

    content = user_input
    if memory_block:
        content = f"{memory_block}\n\n用户问题：{user_input}"

    # ---------- 2. 调用 Agent���带 thread_id 才有记忆） ----------
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=content)]},
            config={"configurable": {"thread_id": session_id}},
        )
    except (ModelRateLimitError, ModelTimeoutError, ModelConnectionError):
        logger.exception("LLM 调用最终失败（限流/超时/连接）")
        return "抱歉，AI 服务暂时不可用（网络波动或请求过于频繁），请稍后重试。"
    except ModelAuthenticationError:
        logger.exception("LLM 鉴权失败")
        return "AI 服务配置异常，请联系管理员检查 API Key 配置。"
    except ModelInvalidRequestError:
        logger.exception("LLM 请求参数非法")
        return "请求内容不符合模型要求，请调整后重试。"
    except ModelError:
        logger.exception("LLM 服务端错误")
        return "抱歉，AI 服务端出现异常，请稍后重试。"
    except Exception as e:
        logger.exception("Agent 执行异常")
        return f"处理请求时出现异常：{type(e).__name__}，请重试。"

    # ---------- 3. 取最后一条 AI 消息 ----------
    messages = result.get("messages", [])
    answer = ""
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "ai" and getattr(msg, "content", ""):
            answer = msg.content
            break
    if not answer and messages:
        answer = getattr(messages[-1], "content", "")

    # ---------- 4. 写入长期记忆 ----------
    if use_memory:
        try:
            extract_and_store(user_input, answer, namespace=user_id)
        except Exception as e:
            logger.warning("记忆写入失败（已忽略）：%s", e)

    return answer


def chat_with_image(
    user_input: str,
    session_id: str = "default",
    user_id: str = "default",
) -> str:
    """支持图片输入的对话

    参数：
        user_input: 用户输入（可能包含图片路径）
        session_id: 会话 ID
        user_id:    用户 ID

    返回：
        Agent 的回答
    """
    try:
        from .vision import extract_image_from_text, get_image_description
    except ImportError:
        from vision import extract_image_from_text, get_image_description

    # 1. 从输入里拆出图片路径
    clean_text, image_paths = extract_image_from_text(user_input)
    if not image_paths:
        # 没有图片，走纯文字流程
        return chat(clean_text, session_id=session_id, user_id=user_id)

    # 2. 有图片 → Qwen-VL 理解图片
    print(f"   [MM] 检测到 {len(image_paths)} 张图片，正在分析...")
    image_descriptions = []
    for img_path in image_paths:
        try:
            desc = get_image_description(img_path, user_text=clean_text or user_input)
            image_descriptions.append(desc)
            print(f"   [MM] 图片 {img_path} 分析完成")
        except Exception as e:
            print(f"   [MM] 图片分析失败：{e}")
            image_descriptions.append("[图片分析失败]")

    # 3. 把图片描述拼进问题
    combined_input = clean_text + "\n\n参考图片内容：\n" + "\n".join(image_descriptions)

    # 4. 走 RAG 流程回答
    return chat(combined_input, session_id=session_id, user_id=user_id)


# ============================
# 第 8 段：测试
# ============================

if __name__ == "__main__":
    # Windows 控制台不支持 emoji，强制 stdout 用 utf-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO)

    print("=" * 50)
    print("测试 Agent（LangChain 1.x + 记忆）")
    print("=" * 50)

    sid = f"test-{int(time.time())}"

    print("\n--- 测试 1：多轮记忆 ---")
    print("用户：我叫忻晨，请记住")
    print("AI：", chat("我叫忻晨，请记住", session_id=sid, user_id="test_user"))

    print("\n用户：我叫什么名字？")
    print("AI：", chat("我叫什么名字？", session_id=sid, user_id="test_user"))

    print("\n--- 测试 2：新会话应该不记得上一轮 ---")
    print("AI：", chat("我叫什么名字？", session_id=sid + "-new", user_id="test_user",
                     use_memory=False))
