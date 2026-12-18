"""离线检索评测脚本：基于 vector_data/*.npz 对比纯词法、纯向量与混合 RRF 检索效果及阈值拒答率。"""
import glob
import json
import os
import time
from pathlib import Path
import numpy as np

from vector_store import CACHE, MIN_SIMILARITY, keywords, model

# 15 道课件内物理问题（覆盖 4 份课件，含同义改写问法）
IN_DOMAIN_CASES = [
    {"q": "位移和路程有什么区别？", "doc_hint": "1-1", "expect": ["位移", "路程"]},
    {"q": "如何用位置矢量描述质点的运动方程和轨道方程？", "doc_hint": "1-1", "expect": ["位置矢量", "运动方程"]},
    {"q": "瞬时速度和平均速度的定义分别是什么？", "doc_hint": "1-1", "expect": ["速度", "极限"]},
    {"q": "加速度矢量怎么定义？和速度变化有什么关系？", "doc_hint": "1-1", "expect": ["加速度", "速度"]},
    {"q": "已知加速度求速度和位置需要用什么积分方法？", "doc_hint": "1-1", "expect": ["积分", "加速度"]},
    {"q": "沿圆轨道运动，快慢不变，为什么还会产生加速度？", "doc_hint": "1-2", "expect": ["加速度", "法向"]},
    {"q": "自然坐标系下切向加速度和法向加速度分别反映什么变化？", "doc_hint": "1-2", "expect": ["切向", "法向"]},
    {"q": "圆周运动中角速度、角加速度与线量之间有什么关系？", "doc_hint": "1-2", "expect": ["角速度", "线量"]},
    {"q": "匀变速圆周运动的角量运动学公式有哪些？", "doc_hint": "1-2", "expect": ["角加速度", "圆周"]},
    {"q": "相对运动中绝对速度、相对速度和牵连速度是什么关系？", "doc_hint": "1-3", "expect": ["相对", "速度"]},
    {"q": "伽利略速度变换公式在什么参考系条件下成立？", "doc_hint": "1-3", "expect": ["参考系", "相对"]},
    {"q": "两个矢量的点乘（标积）是怎么定义的，有什么物理应用？", "doc_hint": "0 ", "expect": ["标积", "矢量"]},
    {"q": "矢量的叉乘（矢积）方向如何判断？", "doc_hint": "0 ", "expect": ["矢积", "矢量"]},
    {"q": "矢量求和的平行四边形法则和解析合成法怎么用？", "doc_hint": "0 ", "expect": ["合成", "矢量"]},
    {"q": "矢量场的通量和散度分别表示什么？", "doc_hint": "0 ", "expect": ["散度", "通量"]},
]

# 5 道课件外/课程管理类拒答测试题（验证相似度阈值拦截能力）
OUT_OF_DOMAIN_CASES = [
    "作业占总成绩多少？迟交怎么扣分？",
    "期末考试具体时间和考场安排是什么？",
    "麦克斯韦方程组的微分形式怎么推导？",
    "量子力学中波函数的统计解释是什么？",
    "推荐几本适合大一的 Python 编程入门书籍。",
]


def load_cached_corpus():
    t0 = time.perf_counter()
    files = sorted(glob.glob(str(CACHE / "*.npz")))
    records, matrices = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            recs = json.loads(str(data["metadata"].item()))
            vecs = data["vectors"].copy()
            records.extend(recs)
            matrices.append(vecs)
    matrix = np.concatenate(matrices)
    load_ms = (time.perf_counter() - t0) * 1000
    return records, matrix, len(files), load_ms


def is_hit(selected_indices, records, case):
    for idx in selected_indices:
        rec = records[idx]
        if case["doc_hint"] in rec["name"] and any(kw in rec["text"] for kw in case["expect"]):
            return True
    return False


def main():
    threshold = float(os.getenv("VECTOR_MIN_SIMILARITY", str(MIN_SIMILARITY)))
    top_k = 5
    records, matrix, doc_count, load_ms = load_cached_corpus()
    encoder = model()

    lexical_hits = 0
    semantic_hits = 0
    hybrid_hits = 0
    query_times_ms = []
    in_max_sims = []

    for case in IN_DOMAIN_CASES:
        q = case["q"]
        t0 = time.perf_counter()
        q_vec = encoder.encode(
            ["为这个句子生成表示以用于检索相关文章：" + q],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        sims = matrix @ q_vec
        in_max_sims.append(float(np.max(sims)))

        q_words = keywords(q)
        lex = [len(q_words & keywords(r["text"])) / max(len(q_words), 1) for r in records]

        sem_order = np.argsort(-sims)
        lex_order = sorted(range(len(records)), key=lambda i: lex[i], reverse=True)

        # 纯词法 Top-K（过滤掉 0 分）
        lex_top = [i for i in lex_order[:top_k] if lex[i] > 0]
        # 纯向量 Top-K
        sem_top = [int(i) for i in sem_order[:top_k]]
        # 混合 RRF + 阈值过滤 Top-K
        scores = np.zeros(len(records))
        for rank, i in enumerate(sem_order):
            scores[i] += 1 / (60 + rank + 1)
        for rank, i in enumerate(lex_order):
            if lex[i] > 0:
                scores[i] += 1 / (60 + rank + 1)
        hyb_top = [
            int(i)
            for i in np.argsort(-scores)
            if float(sims[int(i)]) >= threshold or (lex[int(i)] >= 0.4 and float(sims[int(i)]) >= threshold - 0.1)
        ][:top_k]

        query_times_ms.append((time.perf_counter() - t0) * 1000)

        lexical_hits += int(is_hit(lex_top, records, case))
        semantic_hits += int(is_hit(sem_top, records, case))
        hybrid_hits += int(is_hit(hyb_top, records, case))

    # 课件外拒答测试
    ood_blocked = 0
    ood_max_sims = []
    for q in OUT_OF_DOMAIN_CASES:
        q_vec = encoder.encode(
            ["为这个句子生成表示以用于检索相关文章：" + q],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        sims = matrix @ q_vec
        ood_max_sims.append(float(np.max(sims)))
        q_words = keywords(q)
        lex = [len(q_words & keywords(r["text"])) / max(len(q_words), 1) for r in records]
        passed = [
            int(i)
            for i in range(len(records))
            if float(sims[i]) >= threshold or (lex[i] >= 0.4 and float(sims[i]) >= threshold - 0.1)
        ]
        if not passed:
            ood_blocked += 1

    total_in = len(IN_DOMAIN_CASES)
    total_ood = len(OUT_OF_DOMAIN_CASES)
    print(f"语料规模: {doc_count} 份 PDF / {len(records)} 个分片 | 缓存加载耗时: {load_ms:.1f} ms")
    print(f"相似度阈值: {threshold:.2f} | 平均单次检索耗时: {sum(query_times_ms)/len(query_times_ms):.1f} ms")
    print(f"Top-{top_k} 命中率 - 纯词法: {lexical_hits}/{total_in} ({lexical_hits/total_in*100:.1f}%)")
    print(f"Top-{top_k} 命中率 - 纯向量: {semantic_hits}/{total_in} ({semantic_hits/total_in*100:.1f}%)")
    print(f"Top-{top_k} 命中率 - 混合RRF+阈值: {hybrid_hits}/{total_in} ({hybrid_hits/total_in*100:.1f}%)")
    print(f"域外问题拒答拦截率: {ood_blocked}/{total_ood} ({ood_blocked/total_ood*100:.1f}%)")
    print(f"域内最高相似度区间: [{min(in_max_sims):.3f}, {max(in_max_sims):.3f}] | 域外最高相似度区间: [{min(ood_max_sims):.3f}, {max(ood_max_sims):.3f}]")


if __name__ == "__main__":
    main()
