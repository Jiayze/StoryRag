# 正式应用与轻量实验基线差异审计

时间：2026-10-02T17:12:20.458362+08:00。只读本地产物审计，无服务请求，无正式 Chroma 客户端。

正式集合 `langchain` 的 SQLite 中有 8296 条块记录、20 个源文档、5 部作品。这里是持久化元数据计数，未打开 HNSW 验证其实际检索结果。

|作品|正式正文块|合成角色块|旧构建参数|冻结500/80正文块|500/80同ID同正文|
|---|---:|---:|---|---:|---:|
|哈利波特|390|1|500/80|390|390|
|美国众神|543|5|800/120|888|0|

## 已确认的差异

1. 当前新进程配置为500/80且文档LLM关闭，但现存块和processed产物没有自动迁移；两书构建元数据都记录了LLM富化。正式块与processed正文逐条比较结果见JSON，参数归属依据构建记录及正文核对，不靠当前.env推断。
2. 正式路径仍从processed的chunks.jsonl读取persons，经频次和姓名规则形成known names；从relations.jsonl按evidence_chunk_ids建立关系索引。指定作品时优先使用corpora下产物，未指定或不存在时回退到全局文件。本审计的persons计数是姓名规则过滤之前，不能冒充实际known names数量。
3. 实验local_features将known names替换为本次规则处理的章节人物集合，并把关系索引置空；正式路径没有这两项替换。实验仍保留规则persons、关键词与截取型summary，所以文档LLM关闭不等于没有预处理。
4. 正式基础排序读取persons、chapter_persons、chapter_summary及关系索引；即使最终重排权重为1，基础分仍可影响进入top-120重排的候选。存量字段是否改善或损害具体题目的候选，需要实际分阶段对照。
5. 冻结实验使用每书独立集合，排除了合成角色块，并将密集及关键词约束的向量排序改成全量精确余弦；过滤仍通过独立Chroma集合执行。正式路径调用持久化Chroma近邻检索，现存库也包含其它作品。指定作品过滤可限制范围，不能因此认定其结果与实验一致。
6. 正式持久化schema记录space=cosine，dimension=1024，HNSW参数为`{"ef_construction": 100, "max_neighbors": 16, "ef_search": 100, "num_threads": 12, "batch_size": 100, "sync_threshold": 1000, "resize_factor": 1.2}`。embedding_model标签为BAAI/bge-m3。标签和维度一致不能证明存量向量与本轮服务向量数值相同。

- 哈利波特：正式正文390块，llm_enriched=390，summary=390，persons=389，llm_relations=333；关系索引437条关系、覆盖336个正式正文块。忽略空白后正文均能在所属章定位：390/390；现存char_start/end精确对应正文：2/390。
- 美国众神：正式正文543块，llm_enriched=44，summary=543，persons=390，llm_relations=33；关系索引36条关系、覆盖35个正式正文块。忽略空白后正文均能在所属章定位：543/543；现存char_start/end精确对应正文：0/543。

## 可能影响与尚未验证

- 旧字段、合成角色块、美国众神的不同分块、HNSW近似排序及正文坐标差异都可能影响召回、重排入池或证据定位；本次没有测定各自影响方向和幅度。
- 固定上下文的回答提示试验只能比较回答层；不能把其得分写成正式应用端到端得分。
- 后续须在正式库的隔离副本上冻结查询和预算，对比实际HNSW候选、重排输入、过滤结果、top-k、邻块及回答上下文，才能确认差异。同时改变旧字段和分块会混淆原因，应单独控制；本次未创建该副本、未启动此对照。
- 本审计读取磁盘配置及当前审计进程的环境覆盖；不能确认另一个已运行桌面进程是否仍持有旧设置。

## 完整性与复现

正式SQLite SHA-256前后相同：`True`；值：`a5bedaba1986362db87eeafcf648ae86c1e878e8f9b2df57dc60118a61577126`。
与轻量实验保存的旧式数据库指纹相同：`True`。该旧式指纹是hex正文经过JSON序列化后的SHA-256，与直接文件SHA-256口径不同。
审计脚本只写本报告及runtime_audit.json。JSON含安全配置白名单、字段统计、正文比对、冻结产物及代码指纹。不记录任何API凭证，不反序列化HNSW pickle。

代码依据：retrieval/query.py（产物选择与人物/关系索引），retrieval/ranking.py（基础分和重排入池），retrieval/vectorstore.py（正式向量查询），eval/runners/evaluate_lightweight_scheme.py（local_features及正文产物），eval/runners/evaluate_retrieval_followup.py（exact_search_for）。
