"""
多模态视觉模块
职责：
- Qwen-VL 看图，生成图片描述
- 支持本地图片路径
- 视觉 Prompt 按任务拆分（describe / ocr / table / chart），定义在 core/prompts.py
"""
import os
import base64
from typing import Optional
from openai import OpenAI
from dotenv import load_dotenv

try:
    from .prompts import get_vision_prompt, resolve_vision_task
except ImportError:
    from prompts import get_vision_prompt, resolve_vision_task

load_dotenv()

def get_image_description(image_path, prompt: Optional[str] = None, task: Optional[str] = None, user_text: Optional[str] = None):
    """
    用 Qwen-VL 分析图片，返回描述

    参数：
        image_path: 图片路径，比如 "C:\\Users\\XC\\photo.jpg"
        prompt: 自定义提示词（显式传入时优先，不传则按任务自动选择）
        task: 任务类型 describe|ocr|table|chart（显式指定时优先于关键词识别）
        user_text: 用户原话，用于自动识别任务（如"提取文字"->ocr、"表格"->table）

    返回：
        图片的描述文字
    """
    if prompt is None:
        # 按任务类型选 Prompt：显式 task > 用户原话关键词 > 默认 describe
        prompt = get_vision_prompt(task=task, user_text=user_text)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到图片：{image_path}")

    # 把图片转成 base64
    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")

    # 调 DashScope 的 Qwen-VL
    client = OpenAI(
        api_key=os.getenv("QWEN_API_KEY"),
        base_url=os.getenv("QWEN_BASE_URL"),
    )

    response = client.chat.completions.create(
        model="qwen-vl-plus",  # Qwen-VL-Plus 是付费版，效果好
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        },
                    },
                ],
            }
        ],
    )

    return response.choices[0].message.content


def extract_image_from_text(text):
    """
    从用户输入里找图片路径
    比如："帮我看看这张图 C:\\photo.jpg 怎么样"
    支持的扩展名：.jpg .jpeg .png .gif .bmp .webp

    参数：
        text: 用户输入的文字

    返回：
        (处理过的文本, 图片路径列表)
        如果没找到图片，图片路径列表为空
    """
    import re

    image_extensions = r"\.(jpg|jpeg|png|gif|bmp|webp)"
    pattern = rf'([A-Za-z]:\\[^\s{image_extensions}]*{image_extensions})'

    # Windows 路径： C:\folder\photo.jpg
    windows_paths = re.findall(pattern, text)

    # 也支持正斜杠： C:/folder/photo.jpg
    text_for_slash = text.replace("\\", "/")
    pattern_slash = rf"([A-Za-z]:/[^\s{image_extensions}]*{image_extensions})"
    slash_paths = re.findall(pattern_slash, text_for_slash)

    # 合并结果
    all_paths = windows_paths + slash_paths
    # 去掉重复
    all_paths = list(set(all_paths))

    # 把图片路径从原文删掉，避免干扰
    clean_text = text
    for p in all_paths:
        clean_text = clean_text.replace(p, "").strip()

    return clean_text, all_paths


if __name__ == "__main__":
    print("=" * 50)
    print("测试视觉模块")
    print("=" * 50)

    # 测试 1：从文字里提取图片路径
    print("\n--- 测试 1：提取图片路径 ---")
    test_input = "帮我看看这张图 C:\\Users\\XC\\photo.jpg 怎么样"
    clean_text, image_paths = extract_image_from_text(test_input)
    print(f"原文：{test_input}")
    print(f"提取的图片：{image_paths}")
    print(f"清理后文本：{clean_text}")

    # 测试 2：看图（换成你自己的图片路径）
    print("\n--- 测试 2：看图（把下面路径换成你的）---")
    test_image = r"data\QQ_1774943849385.png"  # <-- 改成你的图片路径
    if os.path.exists(test_image):
        desc = get_image_description(test_image)
        print(f"图片描述：{desc}")
    else:
        print(f"[跳过] 图片不存在：{test_image}")