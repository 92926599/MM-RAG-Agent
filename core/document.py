"""
文档解析模块
职责：
- 把 PDF / Word / TXT 文件解析成纯文本
- 提供统一的调用接口
"""
import os
from typing import Union
from pypdf import PdfReader
from docx import Document

def parse_pdf(file_path:str)->str:
    """
    解析 PDF 文件
    参数:
        file_path: PDF 文件路径
    返回:
        拼接后的纯文本内容
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")
    try:
        reader = PdfReader(file_path)
        pages_text = [page.extract_text() for page in reader.pages]
        """
        pages_text = []
        for page in reader.pages:
        pages_text.append(page.extract_text())
        """
        full_text = "\n".join(pages_text)
        return full_text
    except Exception as e:
        raise RuntimeError(f"PDF 解析失败: {e}")

def parse_docx(file_path: str) -> str:
    """
    解析 Word 文件（.docx）
    参数:
        file_path: Word 文件路径
    返回:
        拼接后的纯文本内容
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")
    try:
        doc = Document(file_path)
        # 读取每个段落
        paragraphs = [para.text for para in doc.paragraphs]
        full_text = "\n".join(paragraphs)
        return full_text
    except Exception as e:
        raise RuntimeError(f"Word 解析失败: {e}")

def parse_txt(file_path: str) -> str:
    """
    解析 TXT 文件
    参数:
        file_path: TXT 文件路径
    返回:
        文件内容
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")
    # 用 utf-8 编码读取，避免中文乱码
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def parse_file(file_path: str) -> str:
    """
    统一入口：根据文件扩展名自动选择解析方式
    参数:
        file_path: 文件路径（支持 .pdf / .docx / .txt）
    返回:
        纯文本内容
    异常:
        ValueError: 不支持的文件格式
    """
    # 获取扩展名（转小写，防止 .PDF 不识别）
    ext = os.path.splitext(file_path)[1].lower()
    # 字典映射 = 策略模式（核心思想）
    parsers = {
        ".pdf": parse_pdf,
        ".docx": parse_docx,
        ".txt": parse_txt,
    }
    if ext not in parsers:
        raise ValueError(
            f"不支持的文件格式: {ext}\n"
            f"目前支持: {list(parsers.keys())}"
        )
    return parsers[ext](file_path)

if __name__ == "__main__":
    print("测试文档解析模块\n")
    # 测试 1：解析 TXT（最容易成功，先测这个）
    print("=" * 50)
    print("测试 1：解析 TXT 文件")
    print("=" * 50)
    # 先在 data/raw/ 创建一个测试 txt
    test_txt_path = "data/raw/test_sample.txt"
    text = parse_file(test_txt_path)
    print(f"解析成功，文本长度: {len(text)} 字符")
    print(f"前 100 字符: {text[:100]}")
    test_pdf_path = "data/raw/test_sample.pdf"
    text = parse_file(test_pdf_path)
    print(f"解析成功，文本长度: {len(text)} 字符")
    print(f"前 100 字符: {text[:100]}")
    test_docx_path = "data/raw/test_sample.docx"
    text = parse_file(test_docx_path)
    print(f"解析成功，文本长度: {len(text)} 字符")
    print(f"前 100 字符: {text[:100]}")