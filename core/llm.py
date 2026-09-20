"""
大语言模型封装模块
职责：
- 封装 DeepSeek（文本对话）
- 封装 Qwen-VL（多模态，文本+图像）
- 提供统一的调用接口
- 我用 langchain 的 ChatOpenAI 统一封装，因为 DeepSeek/Qwen 都兼容 OpenAI 协议
- 这样业务层不需要关心底层用什么模型
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import api_key


# 加载 .env 环境变量
load_dotenv()

def get_deepseek_llm(temperature:float=0.7)->ChatOpenAI:
    """
    获取 DeepSeek 大模型实例
    参数:
        temperature: 温度参数，0=严谨，1=发散，0.7=平衡
    返回:
        ChatOpenAI 实例
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL")
    if not api_key or not base_url:
        print("请检查deepseek的api与url")
    
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model="deepseek-chat",
        temperature=temperature,
        max_tokens=2048,
        )
    
def get_qwen_v1_llm(temperature:float=0.7)->ChatOpenAI:
    api_key = os.getenv("QWEN_API_KEY")
    base_url = os.getenv("QWEN_BASE_URL")
    if not api_key or not base_url:
        print("请检查qwen的api与url")
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model="qwen-vl-max-latest",
        temperature=temperature,
        max_tokens=2048,
        )

if __name__ == "__main__":
    print("测试 DeepSeek")
    llm = get_deepseek_llm()
    result = llm.invoke("用一句话介绍你自己")
    print(f"回复: {result.content}")
    for chunk in llm.stream("讲个50字笑话"):
            print(chunk.content, end="", flush=True)
    print("\n")