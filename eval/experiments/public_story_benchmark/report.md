# 开源故事问答扩样与本地接入记录

日期：2026-10-03。

本轮已下载固定上游版本并完成本地接入，共11,571行带标准答案的QA。中文长故事991题作为下一轮主评测；英文故事10,580题作为补充，保留官方train/val/test。原有49题仅用于回归和案例诊断，不再作为判断预处理收益的主要样本。

当前状态是数据准备完成，尚未在新数据上运行embedding、rerank或回答模型。本轮模型API新增调用为0，没有修改正式向量库、processed、.env或旧实验结果。

## 已取得并接入的数据

| 数据 | QA行数 | 不同上下文/故事 | 已有标注 | 定位 |
|---|---:|---:|---|---|
| CLongEval LStQA small | 294 | 60个context | 中文原文、原题、答案、refered_chunk | 中文较短长度档 |
| CLongEval LStQA medium | 398 | 80个context | 同上 | 中文中长度档 |
| CLongEval LStQA large | 299 | 60个context | 同上 | 中文长长度档 |
| FairytaleQA train | 8,548 | 232篇 | 英文全文、answer1、cor_section及叙事类型 | 开发数据 |
| FairytaleQA val | 1,025 | 23篇 | 英文全文、answer1/answer4、相关段落 | 官方验证集 |
| FairytaleQA test | 1,007 | 23篇 | 同上 | 官方测试集 |

CLongEval三档实测合计991题、200个不同context，归一化后独立正文约969万字符，最长123,626字符。991题都有非空答案和可定位原文证据；990题的证据位置唯一，1题有重复出现位置，按替代证据组保存，不强制两处都召回。没有相同context下重复的归一化问题，也没有跨长度档完全相同的context。

这里的200个context不代表200本互相独立的小说；数据没有书名/书籍ID。small/medium/large只是长度档，也不是train/validation/test。本轮没有按题目随机切分并声称得到新留出集。

FairytaleQA实测合计278篇、10,580行QA，全部有标准答案。10,579题能明确定位官方相关段落；训练集remarkable-rocket中有重复section编号，影响1题，该题保留全部正文和候选坐标，但不猜测哪个段落是gold，严格检索指标暂不使用它。验证与测试题没有这个问题。

FairytaleQA另有8组“相同故事、相同归一化问题”的重复题，每组2行；原始行和答案保留，清单记录，后续不能把它们视作额外独立样本。只数不同故事-问题组合时，两个数据集合计11,563个组合。训练集原question_id有10次重复，导入ID使用split、故事名、CSV行序号，没有覆盖题目。

FairytaleQA是较短的英文儿童故事，最长归一化正文40,508字符、中位9,880字符；它可以补充人物、事件、因果与隐式推理测试，不能代替中文长篇小说测试，也不会与中文样本合成一个总体分数。

## 官方来源与可复查版本

- CLongEval：[作者仓库](https://github.com/zexuanqiu/CLongEval)、[作者数据仓库](https://huggingface.co/datasets/zexuanqiu22/CLongEval)。固定数据revision为`178d74d88f525f494441f94ef8cff9185a3d3b3a`，三份原始JSONL均按官方LFS SHA256与文件大小验证。CLongEval整体7,267例包含7种任务，这里只统计小说/长故事QA，不把其他任务混入题量。
- FairytaleQA：[作者仓库](https://github.com/uci-soe/FairytaleQAData)。固定commit为`a24ddc17364666b7c13a425b9970c87368b03417`，ZIP SHA256为`353ec962a911ea9b2a4fbba2fe9fdebe2a92c392ce4be36194f2062f0ac9a998`。只读取data-by-train-split中的train/val/test，排除all及data-by-origin副本。

CLongEval仓库有MIT许可，FairytaleQA仓库有Apache-2.0许可；原书来源条件保留在官方数据资源中。数据与正文写在已被.gitignore排除的eval/datasets目录，未提交或发布这些材料。

## 还核对了哪些长篇小说QA资源

| 资源 | 已核对规模 | 当前可用性与选择 |
|---|---|---|
| LiteraryQA | 650本、19,061题；test为138本、3,785题 | 答案公开，全文由官方流程从Gutenberg下载清洗；可作为后续英文长篇补充，目前未导入。QA级修订集中于test，不把全量都称为人工修订。 |
| NarrativeQA书籍子集 | 783本、23,290题；书籍test为177本、5,207题 | QA公开，原书另行取得；LiteraryQA由它派生，不能将二者题量相加当作独立数据。 |
| NovelQA | 官方89本、2,305题 | 正式gold答案/evidence未直接公开，HF下载还需gated访问；不能把标称题量当作已取得的可自动评分测试题。 |

来源：[LiteraryQA官方仓库](https://github.com/SapienzaNLP/LiteraryQA)、[LiteraryQA test标注](https://huggingface.co/datasets/sapienzanlp/LiteraryQA/resolve/main/literaryqa_annotations/test.jsonl)、[NarrativeQA官方仓库](https://github.com/google-deepmind/narrativeqa)、[NovelQA官方数据卡](https://huggingface.co/datasets/NovelQA/NovelQA)。LiteraryQA仓库及loader写CC BY-NC-SA 4.0，HF顶部标记却写CC BY-SA 4.0，这处不一致需要保留；其原文另遵守Gutenberg来源条件。

## 本地接入与评测口径

准备脚本为eval/runners/prepare_public_story_benchmark.py，两个模式均只处理本地数据，不创建向量库，不调用模型。

```powershell
.venv/Scripts/python.exe eval/runners/prepare_public_story_benchmark.py --dataset clongeval
.venv/Scripts/python.exe eval/runners/prepare_public_story_benchmark.py --dataset fairytale
```

产物位于：

- `eval/datasets/storyrag_public_benchmarks/clongeval/docs/CLongEval-LStQA-full/`：200份正文。
- `eval/datasets/storyrag_public_benchmarks/clongeval/questions/CLongEval-LStQA-full.json`：991题。
- `eval/datasets/storyrag_public_benchmarks/fairytale/docs/FairytaleQA-full/`：278份正文。
- `eval/datasets/storyrag_public_benchmarks/fairytale/questions/FairytaleQA-full.json`：10,580题及官方split。

坐标基于与实际预处理相同的归一化方法，正文再次归一化保持不变。题目和答案保持官方原样。CLongEval重复原文位置保存为多个替代证据组；FairytaleQA多个相关section保存为一个联合参考组；歧义段落不自动选择第一处。所有题目都保留story_id/doc_name，未来检索可以明确限制对应原文，避免把已有原文的阅读理解协议偷换为无书名的全库检索。

答案与证据都只进入评分数据，不能写入向量库、查询增强提示或预处理内容。FairytaleQA的answer2/3/5/6不是本轮标准gold集合；它们仍保留在原始下载中。题型原始属性保留，没有把启发式分类伪装成官方标签。

## 后续工作的主线

1. 以991题中文长故事为主，先建立全量原文/轻量预处理的隔离检索基线；原49题仅作回归检查。补243个旧缓存不再是扩样前置步骤。
2. 在同题、同模型、同候选预算上做预处理消融。500/800/1200等分块试验按相同4K/8K正文预算比较，分别报告召回池、重排输入、主块及邻块覆盖，不能只比单块命中。
3. 不把CLongEval约729—784字符中位长度的refered_chunk误认为最小必要事实；完整参考片段覆盖会偏好大块，需要与答案质量及固定预算结果一起看。
4. FairytaleQA开发数据用于补充诊断，官方val/test保持分开；中文长篇与英文短故事分别报告。切分时按故事/来源分组，之后单独冻结；长度档本身不作为训练/测试边界。
5. 重度预处理只有在大样本配对结果里收益稳定、且成本可接受时保留。对于跨度较大的故事，统计按context/故事聚类，不能把同一故事下多题都当作完全独立样本。

新数据尚无embedding/rerank缓存。下一步模型运行涉及新增服务输入，应先按本次已准备的全文、题目和方案给出明确数量/字符预算；此前对两本书49题的有限授权不能直接扩展为这批全量外发。

## 验证

新增测试覆盖ID、原题答案保持、归一化坐标、重复引用替代组、联合段落组、源题号重复、段号歧义、官方split及排除all副本。真实上游文件已验哈希，所有本地产物中的证据坐标另作逐题切片校验。全套测试、Ruff和最终验证记录见validation.json。

验证结果：新增64项数据接入测试通过；全项目414项测试通过；Ruff通过。CLongEval的992个候选证据位置均能切回原文证据；FairytaleQA的11,740个候选段落位置均与官方CSV对应段落文字一致。输出题目ID全部唯一，正式库及processed文件哈希保持原样。
