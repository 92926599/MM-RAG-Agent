"""
文本切分模块
职责：
- 长文档 → 切成小段（每段大约 500 字）
- 为什么要切？因为 Embedding 模型对长文本效果不好
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    把长文本切成小段
    
    参数：
        text: 原文（可能很长，几万字）
        chunk_size: 每段多少字（默认 500）
        chunk_overlap: 段和段之间重叠多少字（默认 50）
                        （避免在句子中间断开，丢上下文）
    
    返回：
        切好的小段列表，比如 ["第1段", "第2段", ...]
    
    举个例子：
        "今天天气真好，适合出去玩"（13字）
        chunk_size=5 → ["今天天气", "真好，适", "合出去"]
        chunk_overlap=1 → ["今天天气", "气真好，", "好，适合", "适出去"]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
        # 优先按段落、句子切，最后才按字符切
    )
    chunks = splitter.split_text(text)
    return chunks


if __name__ == "__main__":
    print("测试文本切分\n")
    long_text = (
        "Python 是一门优雅的编程语言。"
        "它语法简洁，易于学习。"
        "Python 广泛应用于数据科学、人工智能、Web 开发等领域。"
        "它的标准库和第三方库非常丰富。"
        "无论是初学者还是专业开发者，都能从中受益。"
        "Python 的设计哲学是'优雅、明确、简单'。"
    )
    print(f"原文长度：{len(long_text)} 字")
    chunks = split_text(long_text, chunk_size=30, chunk_overlap=5)
    print(f"切分成 {len(chunks)} 段：")
    for i, chunk in enumerate(chunks, 1):
        print(f"  [{i}] {chunk}")