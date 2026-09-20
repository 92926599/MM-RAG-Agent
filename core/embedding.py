"""
Embedding 向量化模块
职责：
- 把文本转成向量（数字列表）
- 使用本地模型 BAAI/bge-small-zh-v1.5（中文效果好，轻量）
"""
import os
import numpy as np
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

# 强制离线：模型已在本地，禁止 HF 去 HEAD 检查 adapter_config.json
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# ============================
# 第 1 段：模型配置
# ============================
# 模型名字（去 HuggingFace Hub 下载）
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 向量维度（BGE-small-zh 固定 512，不可改）
EMBEDDING_DIM = 512
# 模型下载到本地哪里（默认用户目录下）
MODEL_CACHE_DIR = r"F:\Python_object\MM-RAG-Agent\.cache\huggingface"

DEVICE = "cpu"

# ============================
# 第 2 段：全局单例（进程内只加载一次）
# ============================
_embedding_instance = None


def get_embedding() -> HuggingFaceBgeEmbeddings:
    """
    获取 Embedding 模型实例（单例模式）
    
    同一进程内只加载一次模型，后续调用直接返回已加载的实例。
    
    返回：
        HuggingFaceEmbeddings 实例
    """
    global _embedding_instance
    
    if _embedding_instance is None:
        print(f"[INFO] 正在加载 Embedding 模型：{MODEL_NAME}")
        print(f"   首次加载会下载模型（约 100MB），请稍等...")
        
        _embedding_instance = HuggingFaceBgeEmbeddings(
            model_name=MODEL_NAME,        # 模型名字
            cache_folder=MODEL_CACHE_DIR, # 下载到哪
            model_kwargs={
                "device": DEVICE,         # cpu / cuda
                "local_files_only": True,  # 强制只用本地文件，不联网
            },
            encode_kwargs={
                "normalize_embeddings": True,  # 归一化，让相似度计算更准
            },
        )
        
        print(f"[OK] Embedding 模型加载完成（维度：{EMBEDDING_DIM}）")
    
    return _embedding_instance
# ============================
# 第 3 段：测试代码
# ============================
if __name__ == "__main__":
    # 测试 1：单条文本
    print("=" * 50)
    print("测试 1：单条文本向量化")
    print("=" * 50)
    
    emb = get_embedding()  # 第一次会加载模型
    
    text = "今天天气真好"
    vector = emb.embed_query(text)  # 单条用 embed_query
    
    print(f"原文：{text}")
    print(f"向量长度：{len(vector)}")
    print(f"前 5 个数字：{vector[:5]}")
    
    # 测试 2：批量文本
    print("\n" + "=" * 50)
    print("测试 2：批量文本向量化")
    print("=" * 50)
    
    texts = [
        "苹果是一种水果",
        "香蕉也是水果",
        "我喜欢吃水果",
    ]
    vectors = emb.embed_documents(texts)  # 批量用 embed_documents
    
    print(f"文本数量：{len(texts)}")
    print(f"向量数量：{len(vectors)}")
    print(f"每个向量维度：{len(vectors[0])}")
    
    # 测试 3：相似度对比
    print("\n" + "=" * 50)
    print("测试 3：相似度对比（手动算余弦相似度）")
    print("=" * 50)
    
    import numpy as np
    v1 = np.array(vectors[0])  # 苹果
    v2 = np.array(vectors[1])  # 香蕉
    v3 = np.array(vectors[2])  # 喜欢吃水果
    
    # 余弦相似度 = 点积 / (|a| * |b|)
    # 因为前面 normalize_embeddings=True，所以 |v| 都是 1
    sim_12 = np.dot(v1, v2)  # 苹果 vs 香蕉
    sim_13 = np.dot(v1, v3)  # 苹果 vs 喜欢吃水果
    
    print(f"苹果 vs 香蕉：相似度 = {sim_12:.4f}")
    print(f"苹果 vs 喜欢吃水果：相似度 = {sim_13:.4f}")
    print(f"结论：{'苹果和香蕉更像' if sim_12 > sim_13 else '苹果和"喜欢吃水果"更像'}")