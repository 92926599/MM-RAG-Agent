"""
MM-RAG-Agent Web 界面（Streamlit）
与控制台版 app.py 并存，复用同一套 core 模块：Agent / 记忆 / 向量库 / 视觉

运行：
    streamlit run web_app.py
"""
import os
import sqlite3
import sys
import uuid

# Streamlit 会接管 stdout/stderr，不能像控制台版那样永久重包输出流。
# 否则原 buffer 被 Streamlit 关闭后，再写入就会报：
# ValueError: I/O operation on closed file
# 这里只在确实有 buffer 且尚未是 utf-8 时做兼容处理；Streamlit 下会跳过。
if getattr(sys.stdout, "encoding", "").lower().replace("-", "") != "utf8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import streamlit as st

st.set_page_config(page_title="MM-RAG-Agent", page_icon="🤖", layout="wide")

UPLOAD_DIR = os.path.join("data", "uploads")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")


# ============================
# 会话状态初始化
# ============================
def init_state():
    if "user_id" not in st.session_state:
        st.session_state.user_id = os.getenv("USER_ID", "default")
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
    if "histories" not in st.session_state:
        st.session_state.histories = {}  # session_id -> [{role, content}]
    if "pending_images" not in st.session_state:
        st.session_state.pending_images = []  # 待提问的图片本地路径
    if "use_memory" not in st.session_state:
        st.session_state.use_memory = True


def current_history():
    return st.session_state.histories.setdefault(st.session_state.session_id, [])


def try_load_history_from_checkpoint():
    """从检查点 SQLite 中恢复当前会话历史（页面刷新后不丢失对话）。

    性能关键：不能直接调用 get_agent().get_state(...)，因为 get_agent() 会
    创建 SqliteSaver、四个 Middleware 和多个 LLM 实例。那样即使只是读取历史，
    也要等完整 Agent 初始化完，输入框才会渲染。这里直接用 sqlite3 读取
    LangGraph 已经写入的检查点 blob，毫秒级完成，真正调用 chat() 时再懒加载 Agent。
    """
    sid = st.session_state.session_id
    if st.session_state.histories.get(sid):
        return

    try:
        from core.agent import CHECKPOINT_DB

        if not os.path.exists(CHECKPOINT_DB):
            return
        conn = sqlite3.connect(f"file:{CHECKPOINT_DB}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            # 兼容不同版本的 checkpoints 表结构：有的有 created_at，有的只有 checkpoint
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(checkpoints)").fetchall()}
            order = "created_at DESC" if "created_at" in columns else "rowid DESC"
            row = conn.execute(
                f"""
                SELECT type, checkpoint
                FROM checkpoints
                WHERE thread_id = ?
                ORDER BY {order}
                LIMIT 1
                """,
                (sid,),
            ).fetchone()
            if not row:
                return

            # 新版 SqliteSaver 用 msgpack / json 两列标记序列化格式。
            # 必须用 LangGraph 自己的 JsonPlusSerializer 解码，直接 json.loads
            # 会在 msgpack 二进制上抛 UnicodeDecodeError。
            from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

            serializer = JsonPlusSerializer()
            checkpoint = serializer.loads_typed((row["type"], row["checkpoint"]))
        finally:
            conn.close()

        # LangGraph SqliteSaver 的 checkpoint 结构：
        # {"channel_values": {"messages": [{"type": "human"/"ai", "content": ...}]}}
        messages = (checkpoint.get("channel_values") or {}).get("messages") or []
        loaded = []
        for m in messages:
            # 反序列化后通常是 HumanMessage / AIMessage 对象，也可能兼容 dict
            role = getattr(m, "type", "") or (m.get("type") or m.get("role") if isinstance(m, dict) else "")
            content = getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")
            if not content or not isinstance(content, str):
                continue
            if role == "human":
                # 去掉我们注入的记忆块前缀，只保留用户可见的问题
                text = content.split("用户问题：")[-1].strip()
                loaded.append({"role": "user", "content": text})
            elif role == "ai":
                loaded.append({"role": "assistant", "content": content})
        if loaded:
            st.session_state.histories[sid] = loaded
    except Exception:
        pass  # 恢复失败就当新会话，不影响使用


def save_upload(uploaded) -> str:
    """把浏览器上传的文件落盘，返回本地路径"""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{uploaded.name}"
    path = os.path.join(UPLOAD_DIR, safe_name)
    with open(path, "wb") as f:
        f.write(uploaded.getvalue())
    return path


# ============================
# 侧边栏：会话 / 用户设置
# ============================
def render_sidebar():
    with st.sidebar:
        st.title("🤖 MM-RAG-Agent")
        st.caption("多模态 RAG 智能问答")

        st.divider()
        st.subheader("会话设置")
        user_id = st.text_input("用户 ID（长期记忆隔离域）", value=st.session_state.user_id)
        if user_id != st.session_state.user_id:
            st.session_state.user_id = user_id or "default"
        st.text_input("当前会话 ID", value=st.session_state.session_id, disabled=True)
        st.session_state.use_memory = st.toggle("启用长期记忆", value=st.session_state.use_memory)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("＋ 新建会话", use_container_width=True):
                st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
                st.session_state.pending_images = []
                st.rerun()
        with col2:
            if st.button("清空显示", use_container_width=True):
                st.session_state.histories[st.session_state.session_id] = []
                st.rerun()

        st.caption("新建会话只清空工作记忆；长期记忆按用户 ID 保留，关掉网页也不会丢。")

        st.divider()
        render_doc_upload()
        st.divider()
        render_knowledge_panel()
        st.divider()
        render_memory_panel()


# ============================
# 侧边栏：文档入库
# ============================
def render_doc_upload():
    st.subheader("📚 知识库入库")
    docs = st.file_uploader(
        "上传 PDF / DOCX / TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="doc_uploader",
    )
    if docs and st.button("开始入库", type="primary", use_container_width=True):
        from core.document import parse_file
        from core.splitter import split_text
        from core.vector_store import add_documents

        for doc in docs:
            path = save_upload(doc)
            try:
                with st.spinner(f"正在处理 {doc.name}（解析 → 切分 → 向量化）..."):
                    text = parse_file(path)
                    chunks = split_text(text)
                    add_documents(chunks, [{"source": doc.name} for _ in chunks])
                st.success(f"✓ {doc.name} 已入库：{len(text)} 字 → {len(chunks)} 个片段")
            except Exception as e:
                st.error(f"✗ {doc.name} 入库失败：{e}")


# ============================
# 侧边栏：知识库管理（和长期记忆面板同款：展示 + 删除）
# ============================
def render_knowledge_panel():
    st.subheader("📖 已入库知识")
    try:
        from core.vector_store import (
            delete_document,
            delete_documents_by_source,
            get_vector_store_stats,
            list_documents,
        )
        stats = get_vector_store_stats()
        docs = list_documents()
    except Exception as e:
        st.warning(f"知识库读取失败：{e}")
        return

    if not docs:
        st.caption("知识库为空。上传 PDF / DOCX / TXT 并点击「开始入库」即可。")
        return

    st.caption(
        f"共 {stats['total_files']} 个文件 / {stats['total_chunks']} 个分块"
    )

    # 按来源文件聚合，显示效果和长期记忆面板一致
    grouped: dict[str, list[dict]] = {}
    for d in docs:
        grouped.setdefault(d.get("source", "未知来源"), []).append(d)

    for source, chunks in grouped.items():
        chunks.sort(key=lambda x: x.get("chunk", 0))
        with st.expander(f"📄 {source}（{len(chunks)} 块）"):
            st.caption(f"来源：{source}")
            for chunk in chunks[:50]:  # 文件很大时限制展示数量，避免卡界面
                chunk_no = chunk.get("chunk", 0)
                with st.expander(f"第 {chunk_no} 块：{chunk['content'][:28]}..."):
                    st.write(chunk["content"])
                    st.caption(f"ID: {chunk['id']}")
                    if st.button("删除这个分块", key=f"del_chunk_{chunk['id']}"):
                        if delete_document(chunk["id"]):
                            st.success("已删除该分块")
                            st.rerun()
                        else:
                            st.error("删除失败")
            if len(chunks) > 50:
                st.caption(f"仅显示前 50 块，剩余 {len(chunks) - 50} 块可删除整个文件。")

            if st.button(
                f"删除整个文件（{len(chunks)} 块）",
                key=f"del_source_{hash(source)}",
                use_container_width=True,
            ):
                deleted = delete_documents_by_source(source)
                if deleted:
                    st.success(f"已删除 {source} 的 {deleted} 个分块")
                    st.rerun()
                else:
                    st.error("删除失败或文件已不存在")


# ============================
# 侧边栏：长期记忆管理
# ============================
def render_memory_panel():
    st.subheader("🧠 长期记忆")
    try:
        from core.memory import delete_memory, list_memories
        memories = list_memories(st.session_state.user_id)
    except Exception as e:
        st.warning(f"记忆读取失败：{e}")
        return

    if not memories:
        st.caption("还没有任何长期记忆。在对话里说「请记住……」即可写入。")
        return

    st.caption(f"共 {len(memories)} 条（用户：{st.session_state.user_id}）")
    for m in memories:
        with st.expander(f"[{m['mem_type']}] {m['content'][:30]}..."):
            st.write(m["content"])
            st.caption(
                f"ID: {m['mem_id']} ｜ 访问 {m['access_count']} 次 ｜ "
                f"重要度 {m['importance']:.1f} ｜ v{m['version']}"
            )
            if st.button("删除这条记忆", key=f"del_{m['mem_id']}"):
                if delete_memory(m["mem_id"], namespace=st.session_state.user_id):
                    st.success("已删除")
                    st.rerun()
                else:
                    st.error("删除失败")


# ============================
# 主区：聊天
# ============================
def render_chat():
    st.header("💬 和知识对话")

    # 待发送图片预览
    if st.session_state.pending_images:
        st.caption("本次提问将带上以下图片（发送后自动清除）：")
        cols = st.columns(min(len(st.session_state.pending_images), 4))
        for i, p in enumerate(st.session_state.pending_images):
            with cols[i % len(cols)]:
                st.image(p, caption=os.path.basename(p), use_container_width=True)
        if st.button("清除待发送图片"):
            st.session_state.pending_images = []
            st.rerun()

    # 图片上传（下一步提问时自动带上）
    imgs = st.file_uploader(
        "上传图片（提问时一起分析，支持多张）",
        type=["jpg", "jpeg", "png", "gif", "bmp", "webp"],
        accept_multiple_files=True,
        key="img_uploader",
    )
    if imgs:
        new_paths = [save_upload(x) for x in imgs]
        if new_paths != st.session_state.pending_images:
            st.session_state.pending_images = new_paths
            st.rerun()

    st.divider()

    # 历史消息
    try_load_history_from_checkpoint()
    for msg in current_history():
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 输入框
    prompt = st.chat_input("输入问题，或粘贴文字后提问（可先在上方上传图片）")
    if prompt:
        handle_question(prompt)


def handle_question(prompt: str):
    history = current_history()
    display_text = prompt
    if st.session_state.pending_images:
        display_text += f"\n\n[图片：{', '.join(os.path.basename(p) for p in st.session_state.pending_images)}]"

    history.append({"role": "user", "content": display_text})
    with st.chat_message("user"):
        st.markdown(display_text)

    # 组装给 Agent 的输入：有图片走多模态路径，没有就走纯文字
    agent_input = prompt
    if st.session_state.pending_images:
        agent_input = prompt + " " + " ".join(st.session_state.pending_images)
    st.session_state.pending_images = []

    with st.chat_message("assistant"):
        with st.spinner("AI 正在思考（必要时会检索知识库 / 分析图片）..."):
            try:
                from core.agent import chat, chat_with_image
                if agent_input != prompt:
                    answer = chat_with_image(
                        agent_input,
                        session_id=st.session_state.session_id,
                        user_id=st.session_state.user_id,
                    )
                else:
                    answer = chat(
                        prompt,
                        session_id=st.session_state.session_id,
                        user_id=st.session_state.user_id,
                        use_memory=st.session_state.use_memory,
                    )
            except Exception as e:
                answer = f"处理出错了：{type(e).__name__}: {e}"
        st.markdown(answer)

    history.append({"role": "assistant", "content": answer})


# ============================
# 主程序
# ============================
def main():
    init_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
