"""
Agent 模块 - 智能决策大脑（LangChain 1.x 新版）
职责：
- 接收用户问题
- 决定要不要调用工具
- 整理工具结果，生成最终回答

API：from langchain.agents import create_agent（LangChain 1.x 新版）
"""
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

from langchain_deepseek import ChatDeepSeek

try:
    from .vector_store import similarity_search
except ImportError:
    from vector_store import similarity_search


# 加载环境变量
load_dotenv()


# ============================
# 第 1 段：定义工具
# ============================

def document_search(query: str) -> str:
    """
    在文档库里搜索相关内容
    
    当用户的问题涉及文档内容、知识查询、资料检索时使用此工具。
    
    参数：
        query: 用户的问题（一个字符串）
    
    返回：
        拼接好的文本（包含来源）
    """
    docs = similarity_search(query, k=3)
    
    if not docs:
        return "未找到相关文档。"
    
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知来源")
        results.append(f"[{i}] (来源: {source})\n{doc.page_content}")
    
    return "\n\n".join(results)


# ============================
# 第 2 段：LLM
# ============================

def get_llm():
    """获取 DeepSeek LLM"""
    return ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
        temperature=0,
    )


# ============================
# 第 3 段：创建 Agent
# ============================

_agent = None

def get_agent():
    """
    单例创建 Agent（用 langchain 1.x 新版 create_agent）
    """
    global _agent
    if _agent is None:
        _agent = create_agent(
            model=get_llm(),
            tools=[document_search],
            system_prompt="你是一个智能助手。优先使用工具检索文档来回答用户的问题。",
        )
    return _agent


# ============================
# 第 4 段：对话入口
# ============================

def chat(user_input: str) -> str:
    """
    和 Agent 对话
    
    参数：
        user_input: 用户输入
    
    返回：
        Agent 的最终回答
    """
    agent = get_agent()
    
    result = agent.invoke({
        "messages": [{"role": "user", "content": user_input}]
    })
    
    # 取最后一条 AI 消息
    return result["messages"][-1].content

def chat_with_image(user_input):
    """
    支持图片输入的对话
    参数：
        user_input: 用户输入（可能包含图片路径）
    返回：
        Agent 的回答
    """
    from core.vision import extract_image_from_text, get_image_description
    # 1. 从输入里拆出图片路径
    clean_text, image_paths = extract_image_from_text(user_input)
    if not image_paths:
        # 没有图片，走原来的纯文字流程
        return chat(clean_text)
    # 2. 有图片 → Qwen-VL 理解图片
    print(f"   [MM] 检测到 {len(image_paths)} 张图片，正在分析...")
    image_descriptions = []
    for img_path in image_paths:
        try:
            desc = get_image_description(img_path)
            image_descriptions.append(desc)
            print(f"   [MM] 图片 {img_path} 分析完成")
        except Exception as e:
            print(f"   [MM] 图片分析失败：{e}")
            image_descriptions.append("[图片分析失败]")
    # 3. 把图片描述拼进问题
    combined_input = clean_text + "\n\n参考图片内容：\n" + "\n".join(image_descriptions)
    # 4. 走 RAG 流程回答
    return chat(combined_input)

# ============================
# 第 5 段：测试
# ============================

if __name__ == "__main__":
    # Windows 控制台不支持 emoji，强制 stdout 用 utf-8
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    print("=" * 50)
    print("测试 Agent（LangChain 1.x 新版）")
    print("=" * 50)
    
    # 测试 1：文档相关问题
    print("\n--- 测试 1：文档相关问题 ---")
    print("用户：Python 是什么？")
    response = chat("Python 是什么？")
    print(f"\n[OK] 最终回答：{response}\n")
    
    # 测试 2：闲聊
    print("\n--- 测试 2：闲聊 ---")
    print("用户：你好呀")
    response = chat("你好呀")
    print(f"\n[OK] 最终回答：{response}\n")

