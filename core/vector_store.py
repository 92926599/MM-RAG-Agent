"""
向量数据库模块
职责：
- 把 Embedding 存到本地
- 根据问题查询最相似的 Top-K 条
- 持久化（程序关了数据还在）

核心概念：
- 向量数据库：按相似度查，不是按关键词查
- Chroma：轻量级向量库，开箱即用
- 持久化：数据存到磁盘，重启不丢
"""
import os
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
try:
    from .embedding import get_embedding
except ImportError:
    from embedding import get_embedding

logger = logging.getLogger(__name__)


# ============================
# 第 1 段：路径配置
# ============================

# 向量库存哪里（项目下 data/vector_store/）
VECTOR_STORE_DIR = os.path.join(
    "data", "vector_store"
)


# ============================
# 第 2 段：创建 / 加载向量库
# ============================

def get_vector_store(collection_name: str = "default") -> Chroma:
    """
    获取向量库实例（单例思想，但 Chroma 内部已缓存）
    
    参数：
        collection_name: 集合名（相当于一张表）
    
    返回：
        Chroma 实例
    
    关键点：
        - persist_directory 指定后，数据自动存到磁盘
        - 不存在会自动创建，存在则加载
    """
    embeddings = get_embedding()
    
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,  # 用哪个模型把文字转向量
        persist_directory=VECTOR_STORE_DIR,  # 数据存哪
    )
    return vector_store


# ============================
# 第 3 段：添加文档（核心）
# ============================

def add_documents(
    texts: List[str],
    metadatas: Optional[List[dict]] = None,
    collection_name: str = "default",
) -> List[str]:
    """
    把文本列表添加到向量库
    
    参数：
        texts: 文本列表，比如 ["苹果是水果", "香蕉也是水果"]
        metadatas: 元数据列表，比如 [{"source": "doc1.pdf"}, ...]
        collection_name: 集合名（不同的知识库用不同名字）
    
    返回：
        添加的文档 ID 列表
    
    工作流程：
        texts → embedding 模型 → 向量 → 存进 Chroma
    """
    vector_store = get_vector_store(collection_name)
    
    # Chroma 接口：from_texts 自动完成 文本→向量→存储
    ids = vector_store.add_texts(
        texts=texts,
        metadatas=metadatas,
    )
    print(f"✅ 已添加 {len(ids)} 条文档到 [{collection_name}]")
    return ids


# ============================
# 第 4 段：相似度检索（最核心）
# ============================

def similarity_search(
    query: str,
    k: int = 3,
    collection_name: str = "default",
) -> List[LCDocument]:
    """
    根据问题找最相似的 K 条文档
    
    参数：
        query: 用户问题
        k: 返回前几条最相似的
        collection_name: 去哪个集合里找
    
    返回：
        Document 列表，每个有 .page_content 和 .metadata

    流程：
        query → 向量化 → 和库里所有向量算相似度 → 排序 → 取前 K 条

    异常处理：
        - Chroma 集合不存在 → 自动创建空集合，返回空列表
        - 检索超时 → 降级为关键词兜底检索
        - 任何异常 → 返回空列表（不让上层崩溃）
    """
    vector_store = get_vector_store(collection_name)

    # ---------- 兜底 1：检索超时保护 ----------
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(
            vector_store.similarity_search,
            query=query,
            k=k,
        )
        try:
            docs = future.result(timeout=SEARCH_TIMEOUT)
        except FuturesTimeoutError:
            future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(f"[WARN] 向量检索超时（>{SEARCH_TIMEOUT}s），降级处理")
            return _fallback_keyword_search(query, k, collection_name)
    except Exception as e:
        pool.shutdown(wait=False, cancel_futures=True)
        print(f"[ERROR] 向量检索失败：{type(e).__name__}: {e}")
        return _fallback_keyword_search(query, k, collection_name)
    else:
        pool.shutdown(wait=False)

    return docs


# 检索超时配置（秒）
SEARCH_TIMEOUT = 10


def list_documents(collection_name: str = "default") -> List[dict]:
    """列出知识库中的全部文档分块（供管理面板展示）。

    返回每个分块的：id / content / source / chunk / metadata。
    """
    try:
        vector_store = get_vector_store(collection_name)
        data = vector_store.get()
    except Exception as e:
        logger.exception("[vector_store] 列出文档失败")
        return []

    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    results = []
    for i, doc_id in enumerate(ids):
        meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
        content = documents[i] if i < len(documents) else ""
        results.append({
            "id": doc_id,
            "content": content,
            "source": meta.get("source", "未知来源"),
            "chunk": meta.get("chunk", 0),
            "metadata": meta,
        })
    return results


def get_vector_store_stats(collection_name: str = "default") -> dict:
    """统计知识库：总分块数、来源文件数、各文件分块数。"""
    docs = list_documents(collection_name)
    by_source: dict[str, int] = {}
    for d in docs:
        source = d.get("source", "未知来源")
        by_source[source] = by_source.get(source, 0) + 1
    return {
        "total_chunks": len(docs),
        "total_files": len(by_source),
        "by_source": by_source,
    }


def delete_document(doc_id: str, collection_name: str = "default") -> bool:
    """按 Chroma ID 删除一个文档分块。"""
    if not doc_id:
        return False
    try:
        get_vector_store(collection_name).delete(ids=[doc_id])
        logger.info("[vector_store] 已删除分块 %s", doc_id)
        return True
    except Exception as e:
        logger.exception("[vector_store] 删除分块失败：%s", e)
        return False


def delete_documents_by_source(source: str, collection_name: str = "default") -> int:
    """按来源文件名删除该文件的所有分块，返回删除数量。

    删除前会先列出匹配 ID，避免误删。
    """
    if not source:
        return 0
    targets = [
        d["id"] for d in list_documents(collection_name)
        if d.get("source") == source
    ]
    if not targets:
        return 0
    try:
        get_vector_store(collection_name).delete(ids=targets)
        logger.info("[vector_store] 已删除来源 %s 的 %s 个分块", source, len(targets))
        return len(targets)
    except Exception as e:
        logger.exception("[vector_store] 批量删除失败：%s", e)
        return 0


def _fallback_keyword_search(query: str, k: int, collection_name: str) -> List[LCDocument]:
    """
    降级方案：向量检索不可用时，用简单关键词匹配兜底

    场景：Chroma 挂了 / 磁盘满 / 超时
    效果不如向量检索，但能保证 Agent 有内容可用，不至于完全失败
    """
    try:
        vector_store = get_vector_store(collection_name)
        # Chroma 的 get() 方法可以拿到全部原始文本，做朴素关键词匹配
        all_data = vector_store.get()
        docs = all_data.get("documents", []) or []
        metadatas = all_data.get("metadatas", []) or []

        keywords = [w for w in query.split() if len(w) > 1]
        if not keywords:
            return []

        scored = []
        for i, text in enumerate(docs):
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                meta = metadatas[i] if i < len(metadatas) else {}
                scored.append((score, LCDocument(
                    page_content=text,
                    metadata=meta or {},
                )))

        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:k]]
    except Exception:
        return []


# ============================
# 第 5 段：测试代码
# ============================

if __name__ == "__main__":
    print("=" * 50)
    print("测试向量数据库")
    print("=" * 50)
    
    # 准备测试数据
    texts = [
        "苹果是一种红色或绿色的水果，富含维生素。",
        "香蕉是黄色的水果，生长在热带地区。",
        "汽车是现代交通工具，主要靠燃油或电力驱动。",
        "飞机是空中交通工具，速度非常快。",
        "Python 是一种编程语言，适合初学者。",
    ]
    
    metadatas = [
        {"source": "水果.txt", "category": "水果"},
        {"source": "水果.txt", "category": "水果"},
        {"source": "交通.txt", "category": "交通"},
        {"source": "交通.txt", "category": "交通"},
        {"source": "编程.txt", "category": "编程"},
    ]
    
    # 测试 1：添加文档（用一个新集合名，避免污染之前的数据）
    print("\n--- 测试 1：添加文档 ---")
    test_collection = "test_collection_1"
    add_documents(texts, metadatas, collection_name=test_collection)
    
    # 测试 2：相似度搜索
    print("\n--- 测试 2：相似度搜索 ---")
    query = "哪种水果是红色的？"
    print(f"问题：{query}")
    results = similarity_search(query, k=2, collection_name=test_collection)
    
    print(f"返回 {len(results)} 条结果：")
    for i, doc in enumerate(results, 1):
        print(f"\n  [{i}] 相似度排序：第 {i} 名")
        print(f"      内容：{doc.page_content}")
        print(f"      来源：{doc.metadata.get('source', '未知')}")
    
    # 测试 3：换个问题
    print("\n--- 测试 3：换个问题 ---")
    query = "天上飞的是什么？"
    print(f"问题：{query}")
    results = similarity_search(query, k=1, collection_name=test_collection)
    for i, doc in enumerate(results, 1):
        print(f"\n  [{i}] 内容：{doc.page_content}")
        print(f"      分类：{doc.metadata.get('category', '未知')}")