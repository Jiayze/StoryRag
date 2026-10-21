# BGE-M3 late chunking 离线扩展评测

题目：49；完整候选：933；语料：哈利波特、美国众神。

主指标使用每题所属语料的完整候选池；global 指标使用合并候选池。原问题直接编码，无 API、LLM、融合检索或重排。
旧题集以指定 gold chunk ID 判定命中，不代表所有能回答问题的相邻段落均已被标注。

| 方法 | 候选池 | H@1 | H@3 | H@10 | H@56 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| independent_cls | corpus | 0.3265 | 0.6531 | 0.7959 | 0.9388 | 0.4858 |
| independent_cls | global | 0.3265 | 0.6531 | 0.7959 | 0.9388 | 0.4824 |
| independent_mean | corpus | 0.2449 | 0.5714 | 0.7551 | 0.9388 | 0.4229 |
| independent_mean | global | 0.2449 | 0.5510 | 0.7347 | 0.9184 | 0.4124 |
| independent_cls_query_mean | corpus | 0.3673 | 0.5918 | 0.7959 | 0.9388 | 0.5028 |
| independent_cls_query_mean | global | 0.3673 | 0.5714 | 0.7755 | 0.9388 | 0.4954 |
| independent_mean_query_cls | corpus | 0.3469 | 0.6327 | 0.7959 | 0.9184 | 0.5002 |
| independent_mean_query_cls | global | 0.3469 | 0.6122 | 0.7959 | 0.9184 | 0.4951 |
| late_mean_2048 | corpus | 0.1429 | 0.1837 | 0.3469 | 0.5918 | 0.1883 |
| late_mean_2048 | global | 0.1224 | 0.1633 | 0.3265 | 0.5102 | 0.1654 |
| late_mean_2048_query_cls | corpus | 0.2653 | 0.3469 | 0.5306 | 0.8163 | 0.3416 |
| late_mean_2048_query_cls | global | 0.2653 | 0.3265 | 0.5306 | 0.7551 | 0.3338 |
| late_mean_4096 | corpus | 0.0612 | 0.0816 | 0.1837 | 0.5306 | 0.0830 |
| late_mean_4096 | global | 0.0204 | 0.0408 | 0.1020 | 0.4082 | 0.0408 |
| late_mean_4096_query_cls | corpus | 0.1224 | 0.2449 | 0.3469 | 0.6939 | 0.1871 |
| late_mean_4096_query_cls | global | 0.1224 | 0.2245 | 0.2857 | 0.6735 | 0.1723 |

## 向量相似度诊断

| 文档表示 | 非对角余弦均值 | 同章余弦均值 | 与独立 mean 余弦均值 |
|---|---:|---:|---:|
| independent_cls | 0.5805 | 0.6504 | — |
| independent_mean | 0.8079 | 0.8456 | — |
| late_mean_2048 | 0.8789 | 0.9190 | 0.8478577136993408 |
| late_mean_4096 | 0.9027 | 0.9500 | 0.8016263246536255 |

池化校验：{"batch_mean_vs_formal_max_abs_error": 7.566995918750763e-08, "single_chunk_late_vs_mean_max_abs_error": 0.0, "single_chunk_cosine": 1.000000238418579, "probe_text": "波罗莫身中多箭，临终前向阿拉贡坦白了自己试图夺取魔戒。"}

BGE-M3 官方 dense 表示为 CLS；mean 与 late mean 是本次实验表示。query_cls 消融仍使用 late mean 文档表示，只用于定位查询池化影响。
