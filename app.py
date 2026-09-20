"""
MM-RAG-Agent 主程序（命令行版）
让用户用自然语言和文档对话

功能菜单：
1. 添加文档（解析 → 切分 → 向量化 → 入库）
2. 提问（Agent 会自动决定要不要检索）
3. 退出

运行：
    python app.py
"""
import os
import sys
import io

# Windows 控制台 emoji 兼容
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ============================
# 第 1 段：导入
# ============================
from core.document import parse_file
from core.splitter import split_text
from core.vector_store import add_documents, similarity_search
from core.agent import chat as agent_chat
from core.embedding import get_embedding
from core.agent import chat_with_image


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
# 第 3 段：交互菜单
# ============================
def show_menu() -> None:
    """打印菜单"""
    print("\n" + "=" * 50)
    print("   MM-RAG-Agent  智能问答系统")
    print("=" * 50)
    print("  [1] 添加文档到知识库")
    print("  [2] 提问（和文档对话）")
    print("  [3] 退出")
    print("=" * 50)


def main() -> None:
    """主循环"""
    print("\n欢迎使用 MM-RAG-Agent！")
    
    while True:
        show_menu()
        choice = input("\n请选择 (1/2/3): ").strip()
        
        # ----- 选项 1：添加文档 -----
        if choice == "1":
            file_path = input("请输入文件路径（支持 .pdf/.docx/.txt）: ").strip()
            
            # 处理用户输入的路径（去掉引号、处理正反斜杠）
            file_path = file_path.strip('"').strip("'")
            
            # 如果路径不存在，提示一下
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
            user_input = input("\n你的问题（可以是图片路径）：").strip().strip('"').strip("'")
                    
            if not user_input:
                print("[WARN] 问题不能为空")
                continue
                    
            # 自动判断：是不是图片路径
            import re
            image_match = re.search(r'([A-Za-z]:[\\/][^\s]+\.(?:jpg|jpeg|png|gif|bmp|webp))', user_input, re.IGNORECASE)
            print(f"[DEBUG] 输入是：{user_input}")
            print(f"[DEBUG] 正则匹配结果：{image_match}")
            print(f"[DEBUG] 文件是否存在：{os.path.exists(image_match.group(1)) if image_match else 'N/A'}")   
            
            if image_match and os.path.exists(image_match.group(1)):
                image_path = image_match.group(1)
                # 把路径从问题里去掉，剩下的当问题
                question = user_input.replace(image_path, "").strip()
                if not question:
                    question = "请描述这张图片"
                        
                print(f"\n[MM] 检测到图片：{image_path}")
                from core.vision import get_image_description
                try:
                    print("[AI 正在分析图片...]")
                    desc = get_image_description(image_path)
                    question = question + "\n\n图片内容：\n" + desc
                except Exception as e:
                    print(f"[ERROR] 看图失败：{e}")
            else:
                question = user_input
                    
            print("\n[AI 正在思考...]")
            try:
                answer = agent_chat(question)
                print(f"\n[回答] {answer}\n")
            except Exception as e:
                print(f"[ERROR] 出错了：{e}")

        
        # ----- 选项 3：退出 -----
        elif choice == "3":
            print("\n再见！")
            break
        
        # ----- 无效输入 -----
        else:
            print("[WARN] 无效选择，请输入 1、2 或 3")


if __name__ == "__main__":
    main()