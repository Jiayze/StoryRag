# StoryRAG

StoryRAG 是一个**本地运行的中文小说 / 长文本知识库问答桌面应用**。它从 `.txt` 文件构建本地 Chroma 向量库,结合元数据与可选的 LLM 预处理增强检索,并以**受检索证据约束**的方式作答、给出引用与可信度护栏。

面向个人阅读 / 研究场景:导入文本 → 建立索引 → 提问 → 查看证据 → 固定上下文继续追问 → 知识库打包导出 / 导入。

**本机运行时，模型请求仍可能把文本发给外部服务。** 模型调用可能产生费用。

| 阶段 | 配置远程服务时可能发出的内容 |
| --- | --- |
| 文档预处理 | 默认使用本地规则。启用 LLM 增强后会发送章节、片段及人物线索 |
| 向量编码 | API 模式发送正文分块、合成索引或检索词。本地 late chunking 使用已缓存的模型 |
| 查询规划与重排 | 启用时分别发送问题和相关线索、问题和候选原文 |
| 回答与重试 | 问题、历史消息、别名提示、固定原文和检索证据。纠正格式或引文时可能附上上次回复 |

## 功能特性

- **桌面界面**(PySide6):左侧建库 / 选库,中间对话,右侧证据与详情。
- **本地预处理**:章节切分、分块、实体抽取、关系线索、合成「角色总表」块。
- **混合检索**:稠密向量 + 词面关键词 + 元数据 + 关系信号 + 分卷过滤,按问题类型动态调权;可选相邻上下文扩展补全叙事上下文。
- **可选 LLM 增强**(DeepSeek 兼容接口):查询规划会一次完成检索词改写与多路检索判断;需要多路检索时,会先完成全部本地检索,再统一生成最终答案。查询规划与本地相邻上下文扩展均可在设置中开关。
- **Embedding 客户端**(SiliconFlow / OpenAI 兼容):分批、**并发、超时、失败退避重试**。
- **知识库管理**:多语料导入、增量更新、别名管理、建库包导出 / 导入、后台建库进度、详细日志与调试证据视图。
- **动态模型列表**:设置页可从 DeepSeek 兼容 API 刷新可用模型列表。

## 目录结构

| 目录 | 职责 |
|------|------|
| `desktop_app/` | PySide6 桌面界面 |
| `knowledge_base/` | 语料导入、预处理编排、Chroma 写入 |
| `preprocessing/` | 文本加载、分块、元数据抽取、产物持久化 |
| `retrieval/` | 查询分析、混合排序、向量库访问、上下文扩展、格式化 |
| `qa/` | 问答主流程、可选分解、追问证据 |
| `llm/` | OpenAI 兼容客户端、提示词、响应 schema、证据约束校验 |
| `core/` | 配置收口与日志 |
| `tests/` | 策略点与纯函数回归测试 |

## 环境要求

- Python **3.11 / 3.12 / 3.13**
- **DeepSeek 兼容**的对话 API Key(答案生成 + 可选 LLM 预处理)
- **SiliconFlow 兼容**的 Embedding API Key(建库与查询向量化)

安装运行依赖:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

开发 / 测试依赖:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 配置

从 `.env.example` 复制一份本地 `.env`,填入你自己的 Key:

```powershell
Copy-Item .env.example .env
```

必填:

```dotenv
DEEPSEEK_API_KEY=
SILICONFLOW_API_KEY=
```

常用可选项:

```dotenv
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_API_BASE=https://api.deepseek.com
RAG_EMBEDDING_MODEL=BAAI/bge-m3
SILICONFLOW_API_BASE=https://api.siliconflow.cn/v1
RAG_EMBEDDING_CONCURRENCY=8       # Embedding 建库并发数,长建库不建议 >16
RAG_TOP_K=3
RAG_QUERY_PREPROCESS_USE_DEEPSEEK=true    # 查询改写和多路检索规划
RAG_DOC_DIR=docs
RAG_PROCESSED_DIR=processed
RAG_CHROMA_DB_DIR=chroma_db
```

更多选项见 `.env.example`。应用内的「设置」对话框也能把这些值写回本地 `.env`。

`RAG_QUERY_PREPROCESS_USE_DEEPSEEK` 会让模型改写问题，并判断是否需要多路检索。`RAG_EXPAND_NEIGHBORS` 默认开启，为排名前 3 个候选片段补入前后相邻 chunk，无需额外调用模型。两项设置保存后会作用于下一次提问。

打包版使用 `%LOCALAPPDATA%\StoryRAG` 保存 `.env`、文档、处理产物、向量库与缓存。若在可执行文件同级创建 `portable.flag`，数据则写入同级的 `data/`。

## 检索与回答

- `RAG_TOP_K` 默认为 3，交互界面范围为 1 至 10。开启查询规划后，模型可能拆出最多 6 个子问题，各路**依次检索**，每路最多保留 `min(top_k, 4)` 个主片段。向量、词面、元数据和关系信号参与排序，可选重排及邻文扩展。
- 同一证据在回答请求中只需一份。先按书和稳定 ID 去重，再合并文档、章节、坐标和重叠字符均匹配的片段。每个子问题保留可用的证据编号。指代追问可参考上一条用户问题。检索不到的部分不应当作否定事实。
- `RAG_EVIDENCE_CHAR_BUDGET=0` 默认不设额外总上限。设为正整数后，固定片段和检索正文共用字符预算。先保留固定片段及各路首个主块，再按排名轮流尝试添加邻文和其他完整片段。若基本证据已超预算，停止生成并提示调整。此限制不含系统提示、历史、标题和元数据，也不等于计费 token。
- 事实回答按结论、证据编号和原句进行核验。程序按 Unicode 字符计算原句位置，检查部分明确的人物互换、说话者和时间顺序错误。原句可定位仍不能保证因果关系或推论正确。开放分析问题允许较宽松的校验。证据不足可以保留为有效拒答，模型调用或格式失败时保留草稿，避免写入成功历史。
- 章节范围限制程序传给模型的检索材料。用户自己输入的内容、模型已有知识以及识别有误的章节仍可能造成剧透。

[固定排名的证据组装对照](eval/experiments/prompt_evidence/report.md)记录了正文规模、引文覆盖、缺失回放和适用范围。

## 使用

启动桌面应用:

```powershell
.\.venv\Scripts\python.exe run_desktop.py
```

直接对 `docs/` 下已有的 `.txt` 建库(命令行):

```powershell
.\.venv\Scripts\python.exe build_db.py
```

打包成 Windows 桌面可执行文件:

```powershell
.\.venv\Scripts\python.exe build_desktop_exe.py
```

典型桌面流程:

1. 启动应用,在「设置」里配置 API Key 与模型;需要时刷新 API 模型列表。
2. 根据速度与质量需求,选择是否启用查询改写 / 多路检索规划和上下文扩展。
3. 导入本地 `.txt` 到新建或已有知识库,在进度窗口查看建库、重建或增量导入状态;需要排查时查看详细日志。
4. 在左侧勾选搜索范围(可选到具体卷),提问。
5. 在右侧查看检索证据,固定有用的上下文用于追问。
6. 需要跨机器迁移时,导出 / 导入建库包。

### Late chunking 试验

安装本地编码所需的可选依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[late-chunking]"
```

设置 `RAG_EMBEDDING_MODE=late_chunking` 后，建库先编码完整章节的长窗口，再按现有 chunk 的字符范围汇聚 token 向量。默认使用本地 `BAAI/bge-m3`，窗口为 7,000 token、窗口重叠 500 token，权重缓存目录为 `cache/hf/hub`。编码器只读取已有缓存，不自动下载模型；缓存缺失时会报错。查询和合成角色索引采用同一模型的独立 mean pooling。

可以先从已有预处理产物取一个章节，建立独立试验库并做一次纯向量检索：

```powershell
.\.venv\Scripts\python.exe scripts/build_late_chunking_db.py --corpus "魔戒" --chapters 1 --question "谁拿走了钥匙？"
```

脚本默认写入 `chroma_db_late_trial`，不修改预处理产物、不调用 LLM 或远程 embedding / rerank API，并拒绝覆盖已有非空目录。再次试验时用 `--db-path` 指定新的目录；用 `--processed-dir` 可指定已有产物位置。CPU 编码长窗口可能耗时较长。

现有主库不会自动转换。原有 CLS / API 向量与 late chunking 的 mean pooling 向量不能混入同一集合，需要独立新库或明确重建。mean pooling 方案目前是实验接入，尚未证明检索效果优于原有方案，应使用同一组问题比较召回结果后再决定是否切换主库。

## 开发

跑测试:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

静态检查:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m compileall app.py app_services.py build_db.py build_desktop_exe.py core desktop_app knowledge_base llm preprocessing qa retrieval run_desktop.py
```

界面冒烟自检(不弹窗,仅验证可加载):

```powershell
.\.venv\Scripts\python.exe run_desktop.py --smoke-test
```

CI(GitHub Actions)会在干净环境里跑 ruff / compileall / pytest。

## 数据与版权

本仓库**刻意不包含**小说原文、受版权文本、生成的 Chroma 向量库、预处理产物、缓存、本地虚拟环境、IDE 状态以及 API Key。以下本地数据已在 `.gitignore` 中忽略:

```
.env  docs/  processed/  chroma_db/  cache/  .venv/  .claude/
```

请**只导入你拥有、已获授权或法律允许处理的文本**。应用导出的建库包可能包含原文与向量,除非你拥有相应权利,否则请按私有内容对待、不要公开分享。

## 说明

- 查询预处理与相邻上下文扩展均为可选质量增强项。关闭查询预处理可以减少一次模型调用;关闭上下文扩展可以减少提示词长度。叙事复杂、指代不清或需要多路核对的问题,通常更适合开启相应增强项。
- 内部仍使用了部分 Chroma 私有集合 API:在锁定的依赖版本下可用,后续加固建议用仓储适配层收口。

## 许可证

[MIT](LICENSE)
