# 公开数据集资源清单（用于 StoryRAG 的验证集 / 测试集）

> 整理时间：2026-09-30
> 用途：给 StoryRAG 的端到端问答评测找**外部**数据，替代/补充现在的 121 题自建集
> （自建集的已知缺陷：题目从库里已有块的原文出，天然偏向「能被检索到的内容」，会高估真实表现）
>
> 标注说明：**【已实测】** = 本次真的下载并解析过，字段和条数都核对过；其余为文档信息，使用前请自行核对。

---

## 零、一句话结论

**有现成的，而且比我预期的贴。** 中文长篇小说问答这个细分方向确实缺少像 SQuAD 那样的标准基准，
但找到了两个可以直接用的：**CLongEval 的长故事问答**（294~2000+ 题，自带 gold 证据块和全文上下文）
和 **CRUD-RAG 的问答子集**（800×3 档多跳难度）。两者都已完成下载链路验证。

推荐优先级：**CLongEval LStQA（第一）> CRUD-RAG questanswer（第二）> LongBench 中文子集（第三）**。

---

## 一、第一梯队：直接可用（叙事型长文本问答）

### 1.1 CLongEval · 长故事问答（LStQA）★ 最匹配 【已实测】

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/zexuanqiu/CLongEval |
| 数据 | https://huggingface.co/datasets/zexuanqiu22/CLongEval |
| 论文 | arXiv 2403.03514（2024） |
| 语言 | 中文 |
| 定位 | 中文长上下文能力基准，7 个任务、7,267 例，其中 2,000+ 为人工标注 QA |

**为什么最匹配**：它的问题形如「小说第一回，金斗坪村的龙王庙建在哪里？」「杨小四在大字报中指责小腿疼做了哪些事？」
—— 和 StoryRAG 的场景几乎同构，而且**字段结构可以直接映射到现有评测集**：

| CLongEval 字段 | 含义 | 对应你现有的字段 |
|---|---|---|
| `query` | 问题 | `question` |
| `answer` | 标准答案 | `gold_answer` |
| `refered_chunk` | **被引用的原文片段（gold 证据）** | `gold_evidence` |
| `chunk_start_token_idx` / `chunk_end_token_idx` | gold 块在全文中的 token 位置 | 可用来算 gold 位置百分位 |
| `context` | 全文 | 建库用的语料 |
| `id` | 唯一 id | `id` |
| `chatglm_length` / `qwen_length` / `internlm2_length` | 三种分词器下的长度 | 上下文窗口适配判断 |

**实测数据（`1-1_long_story_qa/small.jsonl`，本次已下载解析）**：

- 294 条，13.0 MB，**60 个不同故事**（按 context 去重）
- 每题平均 context **13,944 字符**（范围 2,313 ~ 21,857）
- `refered_chunk` 长度中位数 725 字符
- `answer` 长度中位数 6 字符（**短答案**，多为实体/短语，适合做严格判分）
- 每个故事 1~9 道题（多数 3~7 道）
- 疑问词分布：什么 86 / 为什么 59 / 哪 36 / 哪里 18 / 如何 17 / 多少 14 / 谁 9

**三档长度切分（文件已按 token 长度分好，天然就是验证集/测试集的切法）**：

| 文件 | 体积 | 长度区间 | 建议用途 |
|---|---|---|---|
| `1-1_long_story_qa/small.jsonl` | 13.0 MB | 1K–16K token | **验证集**（快速迭代选型） |
| `1-1_long_story_qa/medium.jsonl` | 55.8 MB | 16K–50K token | **测试集 A** |
| `1-1_long_story_qa/large.jsonl` | 86.8 MB | 50K–100K token | **测试集 B**（压力档） |

**CLongEval 的其余 6 个任务**（同仓库）：
`1-2_long_conversation_memory`（长对话记忆）、`2-1_long_story_summarization`（长故事摘要）、
`3-1_stacked_news_labeling`、`3-2_stacked_typo_detection`、`4-1_key_passage_retrieval`（关键段落检索）、
`4-2_table_querying`。其中 **4-1 关键段落检索** 可以直接当检索侧评测用。

许可：仓库内含 LICENSE，数据来源于公开中文小说/故事文本，**商用前请自行核对版权**。

### 1.2 CRUD-RAG · 问答子集 【已实测】

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/IAAR-Shanghai/CRUD_RAG |
| 论文 | arXiv 2401.17043，TOIS 2024 |
| 语言 | 中文 |
| 定位 | 中文 RAG 综合基准，36,166 条测试样本，覆盖 CRUD 四类操作 |

**实测数据（`data/crud_split/split_merged.json`，本次已下载解析，26.9 MB）**：

| 子任务 | 条数 | 字段 | 用途 |
|---|---:|---|---|
| `questanswer_1doc` | 800 | ID, event, news1, questions, answers | **单文档问答（验证集）** |
| `questanswer_2docs` | 797 | 上面 + news2 + `thoughts` | **双文档信息整合（测试集）** |
| `questanswer_3docs` | 797 | 上面 + news3 + `thoughts` | **三文档信息整合（测试集·难）** |
| `event_summary` | 2,000 | event, summary, text, time, url, title | 摘要能力 |
| `continuing_writing` | 1,999 | ID, event, summary, beginning, continuing | 续写能力 |
| `hallu_modified` | 1,268 | 含 hallucinatedContinuation / realContinuation | **幻觉检测** |

- 另有 `data/80000_docs/`：8 万多篇新闻文档，用于搭建检索库。
- 检索库首次建索引约需 3 小时（官方说明，一次性）。
- 官方提示：prompt 是为 ChatGPT 调的；7B 模型对 prompt 很敏感；参考输出风格偏 2023 年，BLEU 类字符串指标会漂。

**契入点**：`questanswer_2docs/3docs` 的 `thoughts` 字段天然对应你的「多子问题拆解」，
而且 1doc→2docs→3docs 是**难度递进的三档**，正好当「验证集 / 测试集 / 压力测试集」。
注意它的语料是**新闻不是小说**，用来验证检索管线的泛化性更合适，不适合验证叙事类理解。

### 1.3 RGB（检索增强生成基准）· 中文部分

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/chen700564/RGB |
| 论文 | arXiv 2309.01431，AAAI 2024 |
| 语言 | 中英双语 |
| 数据 | `data/zh.json`、`zh_refine.json`、`zh_int.json`、`zh_fact.json` |

**它测的是四个能力维度**（这是它最大的价值——你现在的评测集完全没有覆盖后两个）：

| 数据集 | 能力 | 规模（每语言） | 评价指标 |
|---|---|---:|---|
| `zh` / `zh_refine` | 噪声鲁棒性（噪声文档混入时的准确率） | 300 | Accuracy |
| （拒绝子集） | **负面拒绝**（检索不到时应说「信息不足」而不是编） | 300 | Rejection Rate |
| `zh_int` | **信息整合**（跨多文档综合回答） | 100 | Accuracy |
| `zh_fact` | **反事实鲁棒性**（文档含事实错误时能否识别并纠正） | 100 | Error Detection / Correction Rate |

**强烈建议至少接「负面拒绝」和「反事实鲁棒性」这两项**：
它们正好对应你观察到的 hp-03 失效模式（召回失败时模型用先验知识编一个体面的答案），
是能让面试官眼前一亮的评测维度——「我不仅测答对了多少，还测了它该拒答时有没有拒答」。

---

## 二、第二梯队：长文本理解综合基准（含中文子集）

### 2.1 LongBench

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/THUDM/LongBench |
| 数据 | `load_dataset('THUDM/LongBench', <task>, split='test')` |
| 规模 | 21 个任务（14 英 + 5 中 + 2 代码），4,750 条测试数据，多数任务 5k–15k token |

**中文本任务**：`dureader`（中文多文档 QA）、`multifieldqa_zh`（中文多文档 QA）、`vcsum`（中文会议摘要）、
`passage_retrieval_zh`（中文段落检索）、`lsht`（中文长文本分类）。
英文里 `narrativeqa` 与你的场景同源，可作跨语言对照。

统一格式：`{input, context, answers, length, dataset, language, all_classes, _id}`，
**`context` 就是长文本本体**，可用来建库。
另有 **LongBench-E**：长度分布更均匀（0–4k / 4k–8k / 8k+ 各约 1/3），适合做「性能随长度衰减」的分析。

> 注意：HF 上的 `THUDM/LongBench` 仓库只放了 4 个文件（加载脚本），实际数据需用 `datasets` 库拉取，
> 或用第三方镜像（如 `bzantium/LongBench`、`yanbingzheng/LongBench`）。本机 venv 未装 `datasets`。

### 2.2 L-Eval

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/OpenLMLab/LEval |
| 数据 | https://huggingface.co/datasets/L4NLP/LEval |
| 规模 | 20 个子任务、411 篇长文档、平均 7,217 词、2,000+ 人工标注 QA |
| 领域 | 法律、金融、学校讲座、长对话、新闻、**长篇小说**、会议 |

覆盖 **小说** 场景，且标注是人工做的。分封闭型任务（选择题/抽取）和开放型任务（LLM 裁判打分）。

### 2.3 CLongEval 之外的补充

- **BAMBOO**：https://github.com/RUCAIBox/BAMBOO —— 长文本建模多任务基准，含问答与幻觉检测。

---

## 三、第三梯队：检索 / 排序侧（单独测召回质量）

你现在只测端到端，检索侧指标（Recall@K / MRR）用的是自建 gold 块。
如果想让检索评估也独立可信，可以接：

| 数据集 | 说明 | 链接 |
|---|---|---|
| **T2Ranking** | 30 万真实查询 + 200 万互联网段落，**4 级细粒度相关性标注**（不是二值），专门解决假负例 | https://github.com/THUIR/T2Ranking |
| **DuReader_retrieval** | 百度中文检索数据集 | https://github.com/baidu/DuReader |
| **DRCD** | 繁体中文阅读理解（维基），可转简中 | https://github.com/DRCKnowledgeTeam/DRCD |
| **DRCD for Document Retrieval** | 由 DRCD 改造的简体中文**长文档检索**集，规模：测试集 26,920 query / 1,958 文档 / 文档最长 79,189 token，**格式同 LongBench** | https://huggingface.co/datasets/ihainan/DRCD-for-Document-Retrieval-Task |

**T2Ranking 特别值得注意**：它是 4 级相关性标注 + 真实搜索日志，
如果你以后要上 cross-encoder reranker，需要一个有细粒度标注的排序测试集来量化收益，
T2Ranking 是中文场景的现成答案（而且前一轮结论是「先补召回再谈 rerank」，
这个数据集正好服务那一步）。

---

## 四、阅读理解类（短文本为主，适合做对照/冷启动）

| 数据集 | 语言 | 规模 | 链接 | 备注 |
|---|---|---|---|---|
| **CMRC2018** | 中文 | train 10,142 / dev 3,219 / test 1,002 | https://huggingface.co/datasets/hfl/cmrc2018 | 维基段落 + 人工标注，**许可 cc-by-sa-4.0**；含 challenge set（需多句推理） |
| **DRCD** | 繁中 | — | https://github.com/DRCKnowledgeTeam/DRCD | 维基百科，适合迁移学习 |
| **C3** | 中文 | — | https://github.com/nlpdata/c3 | 多选式阅读理解（自由形式 + 多选完形） |
| **DuReader** | 中文 | 100 万+ 文档、20 万+ 问题 | https://github.com/baidu/DuReader | 百度知道/搜索真实问题，含 Yes/No 与描述型 |
| **NarrativeQA** | 英文 | 1,567 篇（书 + 剧本），46,765 QA | https://huggingface.co/datasets/deepmind/narrativeqa | **你要的「小说/剧本全文问答」的鼻祖**，文档平均 6 万 token；只有 29.6% 的答案能在原文中直接找到，其余需综合推理 |

**NarrativeQA 的正确用法**：不建议直接用（英文、答案多为综合推理、判分靠 BLEU/ROUGE 不适合你的场景），
但**它的设计思路值得抄**：问题由人依据「摘要」撰写而非原文，所以问题不会因为看到原文而产生表面线索依赖。
这正好可以修你自建集「题目离原文太近」的偏差。

---

## 五、中文小说语料（自建测试集的原文来源）

如果你想扩充「建库用的小说原文」，再自己出题：

| 数据集 | 规模 | 链接 | 版权风险 |
|---|---|---|---|
| `wdndev/webnovel-chinese` | 约 9,000 本，约 9B token，jsonl（title/chapter/text） | https://huggingface.co/datasets/wdndev/webnovel-chinese | **高**（标签 apache-2.0，但内容是爬取的网文，建议仅内部实验） |
| `steven-fei/webnovel-chinese` | 同上（同源镜像） | https://huggingface.co/datasets/steven-fei/webnovel-chinese | 高 |
| `luolen/ChineseNovels-bucket` | 约 4 万本（网游/言情/同人/科幻/军事），981 MB | https://huggingface.co/buckets/luolen/ChineseNovels-bucket | 高 |

⚠️ **不建议把网文语料写进简历/面试材料**（版权不干净，且质量参差）。
你现有 7 部语料里《哈利波特》《魔戒》等同样有版权问题——面试时主动说明「语料仅本地自用、未分发」是稳妥的。

---

## 六、验证集 / 测试集怎么切（具体建议）

核心原则：**按「故事/文档」切，不按「题目」切**，否则同一篇原文既在验证集又在测试集，等于泄漏。

### 推荐方案（叙事能力主评测）

```
CLongEval LStQA small.jsonl   → 按 context 去重后的 60 个故事
                                 ├─ 45 个故事 → 验证集（迭代调参用，可反复跑）
                                 └─ 15 个故事 → 测试集（只在关键节点跑，不用于调参）
CLongEval LStQA medium/large  → 直接当「泛化测试集」，只跑一次做最终汇报
```

好处：验证集和测试集**同分布**（都是中文长故事），调参和汇报的口径一致；
medium/large 引入长度维度，能回答「系统在 50K–100K 上下文下会不会崩」。

### 补充方案（能力维度补全）

```
CRUD-RAG questanswer_1doc  → 验证集（单文档，简单）
CRUD-RAG questanswer_2docs → 测试集 A（信息整合）
CRUD-RAG questanswer_3docs → 测试集 B（多文档，难）
RGB 中文负面拒绝子集        → 「该拒答时是否拒答」
RGB 中文反事实子集          → 「文档有错时能否识别」
```

### 关于你现有的 121 题

**不要把它当最终测试集**（已在它上面调过权重 → 过拟合）。
建议**降级为开发集（dev）**，并在报告里明确写清三层的角色：

| 集合 | 来源 | 角色 | 能否用于调参 |
|---|---|---|---|
| 121 题自建集 | 自建 | dev / 回归 | ✅ 可以（但结论不能当最终指标） |
| CLongEval small | 外部 | validation | ✅ 可以 |
| CLongEval medium+large、CRUD-RAG 2/3docs、RGB | 外部 | **test** | ❌ 不可以，只跑一次 |

这个「dev / val / test 三层分离」本身就是一个能讲的加分点——
它直接回应了你之前自己承认的「在小样本上反复调参就是过拟合」。

---

## 七、版权与许可（务必注意）

| 数据集 | 许可情况 | 建议 |
|---|---|---|
| CMRC2018 | HF 卡片标注 **cc-by-sa-4.0** | 可用，注意署名与相同方式共享 |
| CLongEval | 仓库含 LICENSE（请自行核对）；文本源为公开中文小说/故事 | 学术研究可用；**商用需核对** |
| CRUD-RAG | 论文配套数据，新闻来源为公开报道 | 研究用途 |
| LongBench / L-Eval | 各子任务许可不一 | 逐个子任务核对 |
| NarrativeQA | HF 上有 dataset card | 使用前核对 |
| 网文语料（webnovel-chinese 等） | 爬取，版权不干净 | **仅内部实验，不要进简历** |
| 现有 7 部小说语料 | 有版权 | 本地自用、不分发，面试时主动说明 |

**一句话**：研究和面试演示没问题，但任何对外发布/商用前都要逐个核对许可。

---

## 八、可直接跑的下载命令（已实测）

```bash
# 1) CLongEval 长故事问答（推荐先跑这个）
cd "C:/Users/31437/PycharmProjects/StoryRag"
.venv/Scripts/python.exe -c "
from huggingface_hub import hf_hub_download
for f in ('small', 'medium', 'large'):
    p = hf_hub_download('zexuanqiu22/CLongEval',
                        f'1-1_long_story_qa/{f}.jsonl',
                        repo_type='dataset',
                        local_dir='eval/datasets/CLongEval')
    print(p)
"

# 2) CRUD-RAG 问答子集（26.9 MB，含 6 个子任务）
mkdir -p eval/datasets/CRUD-RAG
curl -sL -o eval/datasets/CRUD-RAG/split_merged.json \
  "https://raw.githubusercontent.com/IAAR-Shanghai/CRUD_RAG/main/data/crud_split/split_merged.json"

# 3) RGB 中文数据集
git clone --depth 1 https://github.com/chen700564/RGB.git /tmp/RGB
cp /tmp/RGB/data/zh*.json eval/datasets/RGB/
```

**注意**：`eval/datasets/` 建议加进 `.gitignore`（体积大，且部分数据版权敏感）。

---

## 九、落地下一步（如果要做，建议按这个顺序）

1. **写一个格式转换器** `scripts/import_external_eval.py`：
   把 CLongEval 的 `query/answer/refered_chunk/context` 映射成现有评测集格式
   （`question/gold_answer/gold_evidence` + 从 `context` 切块后回填 `gold_chunk_id`）。
   难点在 `gold_chunk_id`：要把 `context` 用现有的 800/120 切块规则重新切一遍，
   再按 `chunk_start_token_idx`/`chunk_end_token_idx`（token 位置，需换算成字符位置）定位 gold 块。
2. **先只接 small 集**（294 题、60 故事），跑通一遍端到端，和现有 121 题的结论对齐。
3. **再接 RGB 的负面拒绝 + 反事实两个子集**——这两个维度现在的评测完全没有，收益最大。
4. **最后跑 CLongEval medium/large** 做长度压力测试，一次性汇报。
