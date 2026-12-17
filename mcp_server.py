"""
MM-RAG-Agent 的 MCP Server（stdio）

把四个能力暴露成标准 MCP 工具：
1. knowledge_search     —— 远程知识库检索（底层复用 core.vector_store）
2. ingest_document      —— 文件解析入库（底层复用 core.document / splitter / vector_store）
3. get_user_profile     —— 用户画像 / 长期记忆查看
4. remember_fact        —— 写入长期记忆
5. forget_fact          —— 删除长期记忆
6. get_weather          —— 天气查询（只读、无害，无需 Key）

运行：
    python mcp_server.py
默认通过 stdio 通信，供 LangChain MCPAdapter / 任意 MCP Client 连接。

设计原则：
- 业务逻辑写在纯函数里，MCP 只做协议包装；这样不装 MCP 依赖也能单测和直接嵌进 Agent
- 写操作（remember/forget/ingest）返回结构化结果，便于 Agent 确认执行成功
- 天气用公开只读 API，失败时返回可读错误文本，不抛 traceback 给模型
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List

from dotenv import load_dotenv

try:
    from core import document as document_module
    from core import memory as memory_module
    from core import splitter as splitter_module
    from core import vector_store as vector_store_module
except ImportError:
    import document as document_module
    import memory as memory_module
    import splitter as splitter_module
    import vector_store as vector_store_module

load_dotenv()
logger = logging.getLogger(__name__)

UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join("data", "uploads"))


# ============================
# 工具 1：远程知识库检索
# ============================

def knowledge_search(query: str, k: int = 3) -> str:
    """检索本地知识库中的相关文档片段。

    当问题涉及公司制度、文档流程、日期、金额、内部规定时使用。
    返回带来源编号的片段；没有结果时明确说明未找到。
    """
    query = (query or "").strip()
    if not query:
        return "检索失败：查询词为空。"

    try:
        docs = vector_store_module.similarity_search(query, k=max(1, min(int(k), 10)))
    except Exception as e:
        logger.exception("[mcp] 知识库检索失败")
        return f"知识库检索失败：{type(e).__name__}，请稍后重试。"

    if not docs:
        return "知识库中没有检索到相关内容。请换一个角度提问，或直接说明无法回答。"

    lines: List[str] = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        lines.append(f"[{i}] (来源: {source})\n{doc.page_content}")
    return "\n\n".join(lines)


# ============================
# 工具 2：文件解析入库
# ============================

def ingest_document(file_path: str) -> str:
    """把 PDF / DOCX / TXT 文件解析、切分、向量化后写入知识库。

    支持用户上传的文档；返回文件名、页数/段落数和入库块数。
    """
    file_path = (file_path or "").strip().strip('"').strip("'")
    if not file_path:
        return "入库失败：文件路径为空。"
    if not os.path.exists(file_path):
        # Web 上传的文件一般落在 data/uploads/，自动补一次相对路径
        alt = os.path.join(UPLOAD_DIR, os.path.basename(file_path))
        if os.path.exists(alt):
            file_path = alt
        else:
            return f"入库失败：找不到文件 {file_path}。"

    try:
        text = document_module.parse_file(file_path)
        if not text or not text.strip():
            return "入库失败：文件解析后没有可入库的文本。"
        chunks = splitter_module.split_text(text)
        if not chunks:
            return "入库失败：文本切分后为空。"

        metadatas = [
            {"source": os.path.basename(file_path), "chunk": i}
            for i in range(len(chunks))
        ]
        vector_store_module.add_documents(chunks, metadatas)
        return (
            f"入库成功：{os.path.basename(file_path)}，"
            f"解析文本 {len(text)} 字符，切分 {len(chunks)} 块并写入向量库。"
        )
    except Exception as e:
        logger.exception("[mcp] 文件入库失败")
        return f"入库失败：{type(e).__name__}: {e}"


# ============================
# 工具 3 & 4：用户画像 / 长期记忆
# ============================

def get_user_profile(namespace: str = "default", query: str = "用户偏好 基本信息") -> str:
    """查看某用户的长期记忆（用户画像）。

    namespace 传 user_id；query 用于按语义召回相关记忆。
    """
    namespace = (namespace or "default").strip()
    try:
        records: List[Dict[str, Any]] = memory_module.list_memories(namespace, include_archived=False)
    except Exception as e:
        logger.exception("[mcp] 读取用户画像失败")
        return f"读取用户画像失败：{type(e).__name__}。"

    if not records:
        return f"用户 {namespace} 暂无长期记忆。"

    # 有查询词时优先展示语义相关的条目，其余按时间倒序补全
    ranked = list(records)
    if query and query.strip():
        try:
            hits = memory_module.search_memories(query, namespace=namespace, k=5, touch=False)
            hit_ids = {h.get("mem_id") for h in hits}
            ranked.sort(key=lambda r: (r.get("mem_id") not in hit_ids, -float(r.get("updated_at", 0))))
        except Exception as e:
            logger.warning("[mcp] 画像语义排序失败，按时间倒序展示：%s", e)
            ranked.sort(key=lambda r: -float(r.get("updated_at", 0)))

    lines = [f"用户 {namespace} 的长期记忆（共 {len(records)} 条）："]
    for r in ranked[:30]:
        lines.append(
            f"- [{r.get('mem_type', 'fact')}] {r.get('content', '')} "
            f"(重要度 {r.get('importance', 0):.2f}, v{r.get('version', 1)})"
        )
    return "\n".join(lines)


def remember_fact(content: str, namespace: str = "default", mem_type: str = "fact", importance: float = 0.7) -> str:
    """把一条明确事实/偏好写入长期记忆。

    只记用户明确表达的内容；不要记模型自己的推断。
    mem_type 可选 preference / fact / conclusion。
    """
    content = (content or "").strip()
    if not content:
        return "写入失败：记忆内容为空。"
    if mem_type not in ("preference", "fact", "conclusion"):
        mem_type = "fact"
    try:
        result = memory_module.add_memory(
            content,
            namespace=(namespace or "default").strip(),
            mem_type=mem_type,
            source="user_explicit",
            importance=max(0.0, min(1.0, float(importance))),
        )
    except Exception as e:
        logger.exception("[mcp] 写入长期记忆失败")
        return f"写入失败：{type(e).__name__}。"

    if result == "skipped":
        return "未写入：空内容或推断型内容不会进入长期记忆。"
    return f"已记住（{mem_type}）：{content}"


def forget_fact(mem_id: str, namespace: str = "default") -> str:
    """按记忆 ID 删除一条长期记忆（同时删 SQLite 记录和向量索引）。"""
    mem_id = (mem_id or "").strip()
    if not mem_id:
        return "删除失败：mem_id 为空。可先调用 get_user_profile 查看记忆 ID。"
    try:
        ok = memory_module.delete_memory(mem_id, namespace=(namespace or "default").strip())
    except Exception as e:
        logger.exception("[mcp] 删除长期记忆失败")
        return f"删除失败：{type(e).__name__}。"
    return "已删除该条记忆。" if ok else "未找到该记忆或已删除，请检查 mem_id 是否正确。"


# ============================
# 工具 5：天气查询（只读 / 无害）
# ============================

def get_weather(city: str) -> str:
    """查询指定城市当前天气（只读，无需 API Key）。

    数据来自 Open-Meteo 免费公开接口，失败时返回可读错误。
    """
    city = (city or "").strip()
    if not city:
        return "查询失败：城市名为空。"

    try:
        import requests

        # 1) 地理编码：城市名 -> 经纬度（支持中文）
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "zh", "format": "json"},
            timeout=8,
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"没有找到城市 {city}，请检查城市名。"

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        label = place.get("name", city)

        # 2) 当前天气：温度 / 风速 / 天气码
        data = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=8,
        ).json()
        cur = data.get("current") or {}
        temp = cur.get("temperature_2m")
        humidity = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        code = cur.get("weather_code")
        return (
            f"{label} 当前天气：温度 {temp}°C，湿度 {humidity}%，"
            f"风速 {wind} km/h，天气码 {code}。"
        )
    except Exception as e:
        logger.exception("[mcp] 天气查询失败")
        return f"天气查询失败：{type(e).__name__}，请稍后重试。"


# ============================
# MCP Server 暴露（可选依赖，缺失不影响上面的纯函数）
# ============================

def build_mcp_server():
    """构造 FastMCP Server。需要 pip install fastmcp（或 langchain[mcp]）。"""
    from fastmcp import FastMCP

    mcp = FastMCP("MM-RAG-Agent")

    @mcp.tool()
    def knowledge_search_tool(query: str, k: int = 3) -> str:
        """检索本地知识库中的相关文档片段，涉及公司制度/文档内容时使用。"""
        return knowledge_search(query, k)

    @mcp.tool()
    def ingest_document_tool(file_path: str) -> str:
        """把 PDF/DOCX/TXT 文件解析切分后入库；参数是本地文件路径。"""
        return ingest_document(file_path)

    @mcp.tool()
    def get_user_profile_tool(namespace: str = "default", query: str = "用户偏好 基本信息") -> str:
        """查看用户长期记忆/画像；namespace 传 user_id。"""
        return get_user_profile(namespace, query)

    @mcp.tool()
    def remember_fact_tool(content: str, namespace: str = "default", mem_type: str = "fact", importance: float = 0.7) -> str:
        """写入一条用户明确表达的长期记忆/偏好。"""
        return remember_fact(content, namespace, mem_type, importance)

    @mcp.tool()
    def forget_fact_tool(mem_id: str, namespace: str = "default") -> str:
        """按 mem_id 删除一条长期记忆。"""
        return forget_fact(mem_id, namespace)

    @mcp.tool()
    def get_weather_tool(city: str) -> str:
        """查询城市当前天气（只读，无需 Key）。"""
        return get_weather(city)

    return mcp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    server = build_mcp_server()
    # stdio 模式：stdout 必须只输出 MCP 协议内容，日志走 stderr
    server.run(transport="stdio")
