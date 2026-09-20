"""
测试 API Key 是否能正常调用
用法：python test_keys.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def test_deepseek():
    """测试 DeepSeek Key"""
    print("\n" + "=" * 50)
    print("🔍 测试 DeepSeek Key...")
    print("=" * 50)

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL")

    # 检查 Key 是否填写
    if not api_key or api_key == "your_deepseek_key_here":
        print("❌ DEEPSEEK_API_KEY 没填或没改！")
        return False

    print(f"✅ Key 长度: {len(api_key)} 字符")
    print(f"✅ Base URL: {base_url}")

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)

        response = client.chat.completions.create(
            model="deepseek-chat",  # DeepSeek 的对话模型
            messages=[
                {"role": "user", "content": "你好，请用一句话介绍你自己"}
            ],
            max_tokens=100
        )

        result = response.choices[0].message.content
        print(f"✅ 调用成功！")
        print(f"📝 DeepSeek 回复: {result}")
        return True

    except Exception as e:
        print(f"❌ 调用失败: {e}")
        return False


def test_qwen():
    """测试 Qwen Key（多模态）"""
    print("\n" + "=" * 50)
    print("🔍 测试 Qwen Key...")
    print("=" * 50)

    api_key = os.getenv("QWEN_API_KEY")
    base_url = os.getenv("QWEN_BASE_URL")

    if not api_key or api_key == "your_qwen_key_here":
        print("❌ QWEN_API_KEY 没填或没改！")
        return False

    print(f"✅ Key 长度: {len(api_key)} 字符")
    print(f"✅ Base URL: {base_url}")

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)

        # 测试纯文本（Qwen-VL 也支持纯文本对话）
        response = client.chat.completions.create(
            model="qwen-vl-plus",  # 多模态模型
            messages=[
                {"role": "user", "content": "你好，请用一句话介绍你自己"}
            ],
            max_tokens=100
        )

        result = response.choices[0].message.content
        print(f"✅ 调用成功！")
        print(f"📝 Qwen 回复: {result}")
        return True

    except Exception as e:
        print(f"❌ 调用失败: {e}")
        return False


if __name__ == "__main__":
    print("\n🚀 开始测试 API Keys\n")

    deepseek_ok = test_deepseek()
    qwen_ok = test_qwen()

    print("\n" + "=" * 50)
    print("📊 测试结果汇总")
    print("=" * 50)
    print(f"DeepSeek: {'✅ 通过' if deepseek_ok else '❌ 失败'}")
    print(f"Qwen:     {'✅ 通过' if qwen_ok else '❌ 失败'}")
    print()