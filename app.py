"""
MM-RAG-Agent 主程序（命令行版）
让用户用自然语言和文档对话

功能菜单：
1. 添加文档（解析 → 切分 → 向量化 → 入库）
2. 提问（Agent 会自动决定要不要检索；支持多轮 + 图片）
3. 记忆管理（查看 / 删除）
4. 新建会话（清空工作记忆，长期记忆保留）
5. 退出

运行：
    python app.py
"""
import os
import sys
import io
import time
import uuid

# Windows 控制台 emoji 兼容
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ============================
# 第 1 段：导入
# ============================
from core.document import parse_file
from core.splitter import split_text
from core.vector_store import add_documents
from core.agent import chat as agent_chat
from core.memory import list_memories, delete_memory, decay_and_archive


# ============================
# 第 2 段：添加入库流程（核心业务）
# ============================
def add_file_to_kb(file_path: str, collection_name: str = "default") -> None:
    """
    把一个文件加入知识库

    流程：
        文件 → 解析成纯文本 → 切分成小段 → 向量化 → 存进 Chroma

    参数：
        file_path: 文件路径，比如 "data/raw/test.txt"
        collection_name: 存到哪个集合（默认 "default"）
    """
    print(f"\n[STEP 1/4] 正在解析文件：{file_path}")
    text = parse_file(file_path)
    print(f"   ✓ 解析完成，共 {len(text)} 字")

    print(f"\n[STEP 2/4] 正在切分文本...")
    chunks = split_text(text)
    print(f"   ✓ 切分成 {len(chunks)} 段")

    print(f"\n[STEP 3/4] 正在向量化（这步最慢，需要 5-10 秒）...")
    # 准备每段的元数据（标清楚来自哪个文件）
    metadatas = [{"source": file_path} for _ in chunks]

    print(f"\n[STEP 4/4] 正在存入向量库...")
    add_documents(chunks, metadatas, collection_name=collection_name)
    print(f"\n[DONE] 文件已成功入库！\n")


# ============================
# 第 3 段：记忆管理
# ============================
def show_memories(user_id: str) -> None:
    """列出当前用户的长期记忆"""
    memories = list_memories(user_id)
    if not memories:
        print("\n[MEM] 还没有任何长期记忆。")
        return
    print(f"\n[MEM] 共 {len(memories)} 条长期记忆：")
    for m in memories:
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(m["updated_at"]))
        print(f"  {m['mem_id']}  [{m['mem_type']}]  访问{m['access_count']}次  {ts}")
        print(f"      {m['content']}")


def remove_memory(user_id: str) -> None:
    """按 ID 删除一条长期记忆"""
    show_memories(user_id)
    mem_id = input("\n要删除的记忆 ID（直接回车取消）: ").strip()
    if not mem_id:
        return
    if delete_memory(mem_id, namespace=user_id):
        print(f"[OK] 已删除 {mem_id}")
    else:
        print(f"[WARN] 未找到记忆 {mem_id}")


# ============================
# 第 4 段：交互菜单
# ============================
def show_menu(session_id: str, user_id: str) -> None:
    """打印菜单"""
    print("\n" + "=" * 50)
    print("   MM-RAG-Agent  智能问答系统")
    print("=" * 50)
    print(f"  会话: {session_id}   用户: {user_id}")
    print("  [1] 添加文档到知识库")
    print("  [2] 提问（和文档对话，支持多轮 / 图片路径）")
    print("  [3] 记忆管理（查看 / 删除）")
    print("  [4] 新建会话（长期记忆保留）")
    print("  [5] 退出")
    print("=" * 50)


def main() -> None:
    """主循环"""
    # 会话 ID：决定工作记忆 / 情景记忆的范围
    session_id = f"session-{uuid.uuid4().hex[:8]}"
    # 用户 ID：决定长期记忆的隔离域
    user_id = os.getenv("USER_ID", "default")

    # 启动时做一次记忆归档（清理长期不用的低价值记忆）
    try:
        decay_and_archive(user_id)
    except Exception as e:
        print(f"[WARN] 记忆归档跳过：{e}")

    print("\n欢迎使用 MM-RAG-Agent！")
    print("提示：同一会话内我会记住上下文；跨会话则依赖长期记忆。")

    while True:
        show_menu(session_id, user_id)
        choice = input("\n请选择 (1/2/3/4/5): ").strip()

        # ----- 选项 1：添加文档 -----
        if choice == "1":
            file_path = input("请输入文件路径（支持 .pdf/.docx/.txt）: ").strip()
            file_path = file_path.strip('"').strip("'")

            if not os.path.exists(file_path):
                print(f"[ERROR] 找不到文件：{file_path}")
                print("        请确认路径是否正确")
                continue

            try:
                add_file_to_kb(file_path)
            except Exception as e:
                print(f"[ERROR] 入库失败：{e}")

        # ----- 选项 2：提问 -----
        elif choice == "2":
            user_input = input("\n你的问题（可以是图片路径）: ").strip().strip('"').strip("'")
            if not user_input:
                print("[WARN] 问题不能为空")
                continue

            print("\n[AI 正在思考...]")
            try:
                # 图片路径的识别与 Qwen-VL 调用统一由 chat_with_image 负责，
                # 这里不再重复实现。
                from core.agent import chat_with_image
                answer = chat_with_image(user_input, session_id=session_id, user_id=user_id)
                print(f"\n[回答] {answer}\n")
            except Exception as e:
                print(f"[ERROR] 出错了：{e}")

        # ----- 选项 3：记忆管理 -----
        elif choice == "3":
            show_memories(user_id)
            sub = input("\n[d] 删除一条  [回车] 返回: ").strip().lower()
            if sub == "d":
                remove_memory(user_id)

        # ----- 选项 4：新建会话 -----
        elif choice == "4":
            session_id = f"session-{uuid.uuid4().hex[:8]}"
            print(f"\n[NEW] 已切换到新会话：{session_id}")
            print("      工作记忆已清空，长期记忆仍然保留。")

        # ----- 选项 5：退出 -----
        elif choice == "5":
            print("\n再见！")
            break

        # ----- 无效输入 -----
        else:
            print("[WARN] 无效选择，请输入 1-5")


if __name__ == "__main__":
    main()
