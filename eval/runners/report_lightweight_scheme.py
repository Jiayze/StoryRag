"""从完整实验记录生成当前方案与Git已提交版本的差异报告。"""

from __future__ import annotations

import collections
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "runners"))
import evaluate_lightweight_scheme as experiment
from evaluate_retrieval_optimization import write_json

OUT = experiment.OUT


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    rows, query_rows = read("retrieval.json"), read("query_results.json")
    decision, answers, audit = read("chunk_decision.json"), read("answers.json"), read("answer_audit.json")
    if len(rows) != 8 or len(query_rows) != 2 or len(answers) != 98 or not all(r["valid"] for r in rows + query_rows):
        raise ValueError("完整有效的检索和98份回答都完成后才允许出报告")
    qids = set(audit["reviewed_ids"])
    if set(answers) != {f"{mode}:{qid}" for mode in ("off", "on") for qid in qids} or len(qids) != 49:
        raise ValueError("逐条审查清单不完整")
    prepared = read("prepared.json")
    if experiment.formal_hash() != prepared["formal_db_hash"]:
        raise ValueError("正式数据库指纹变化")
    base = [r for r in rows if r["size"] == decision["selected_size"] and r["expand"] == decision["expand_neighbors"]]
    for mode, group in (("off", base), ("on", query_rows)):
        for row in group:
            for qid, record in row["records"].items():
                if answers[f"{mode}:{qid}"]["context_sha256"] != experiment.digest(record["context_text"]):
                    raise ValueError("回答与最终检索上下文不一致")
    comparison = {key: experiment.paired(base, query_rows, key) for key in ("full8k", "rr")}
    test_log = (OUT / "tests_final.log").read_text(encoding="utf-8-sig")
    test_passed = re.search(r"(\d+) passed", test_log)
    if not test_passed or re.search(r"\d+ (?:failed|error)", test_log):
        raise ValueError("完整回归未通过")
    if "All checks passed!" not in (OUT / "lint.log").read_text(encoding="utf-8-sig"):
        raise ValueError("静态检查未通过")
    grades, blocked, usable = {}, {}, {}
    for mode in ("off", "on"):
        grades[mode] = dict(collections.Counter(audit["exceptions"].get(key, {}).get("grade", audit["default_grade_after_review"])
                                              for key in answers if key.startswith(mode + ":")))
        blocked[mode] = sum(a["response"]["is_blocked"] for key, a in answers.items() if key.startswith(mode + ":"))
        usable[mode] = sum(not a["response"]["is_blocked"] and audit["exceptions"].get(key, {}).get("grade", audit["default_grade_after_review"]) == "complete_core_answer"
                           for key, a in answers.items() if key.startswith(mode + ":"))
    embedding, rerank = read("embedding_attempts.json"), read("rerank_attempts.json")
    if not all(a["status"] == "complete" for a in embedding + rerank) or any(a["missing"] for a in rerank):
        raise ValueError("服务调用不完整")
    costs = {"embedding_texts": sum(a["texts"] for a in embedding), "embedding_chars": sum(a["chars"] for a in embedding),
             "embedding_requests": sum(math.ceil(a["texts"] / 16) for a in embedding),
             "rerank_pairs": sum(a["pairs"] for a in rerank), "rerank_chars": sum(a["chars"] for a in rerank),
             "rerank_requests": len(rerank)}
    for phase in ("query", "answer"):
        attempts = read(f"{phase}_attempts.json")
        if not all(a["status"] == "complete" for a in attempts):
            raise ValueError("官方调用未完成")
        costs[phase] = {"calls": len(attempts), "prompt_tokens": sum(a["usage"].get("prompt_tokens", 0) for a in attempts),
                        "completion_tokens": sum(a["usage"].get("completion_tokens", 0) for a in attempts),
                        "seconds": sum(a["seconds"] for a in attempts)}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = {"date": "2026-10-02", "git_baseline": commit, "chunk_decision": decision,
               "query_comparison": comparison, "answer_grades": grades, "low_confidence": blocked,
               "complete_and_not_blocked": usable, "costs": costs, "query_llm_enabled": True,
               "document_llm_enabled": False, "formal_database_unchanged": True,
               "tests_passed": int(test_passed.group(1)), "lint_passed": True,
               "limitations": ["现有调优题，无留出集", "单次回答和助手审查，不是盲测", "检索使用精确余弦，未做生产HNSW性能测试",
                               "30题明确引文、19题旧块代理", "正式库仍含旧产物", "官方实验非思考2048输出上限，回答不重试",
                               "4K/8K是离线正文预算，实际回答使用完整检索上下文"]}
    write_json(OUT / "summary.json", summary)
    profile = ("RAG_PREPROCESS_USE_DEEPSEEK=false\nRAG_QUERY_PREPROCESS_USE_DEEPSEEK=true\n"
               f"RAG_PREPROCESS_CHUNK_SIZE={decision['selected_size']}\nRAG_PREPROCESS_CHUNK_OVERLAP={decision['selected_overlap']}\n"
               "RAG_TOP_K=10\nRAG_FETCH_K=56\nRAG_RERANK_ENABLED=true\nRAG_RERANK_MODEL=BAAI/bge-reranker-v2-m3\n"
               "RAG_RERANK_WEIGHT=1.0\nRAG_RERANK_TOP_N=120\nRAG_RERANK_FUSION=blend\n"
               "RAG_MIN_HYBRID_SCORE=0.0\nRAG_EXACT_KEYWORD_FIRST=false\n")
    (OUT / "selected_profile.env").write_text(profile, encoding="utf-8")
    lines = [
        "# StoryRag 轻量方案执行与策略差异报告", "", "日期：2026-10-02。", "",
        "采用轻量规则预处理、BGE-M3原文与关键词召回、BGE专用重排、本地邻块补全、原文依据回答。保持500/80分块和查询增强；默认关闭文档LLM增强。没有恢复事实句或生成问题索引。", "",
        "本轮完成两部书49题的八组分块/邻块配置、两组查询配置和98次回答生成。800/120未达到预先约定的切换门槛；查询增强的证据覆盖有一题收益，答案得失混合，不能宣称整体回答准确率提升。", "",
        "## 与已提交版本的策略差异", "",
        f"比较基准是Git HEAD `{commit}`（0580f24，修复事件问答关键证据召回）。配置列区分提交时源码默认值和当前本地运行值；无法从Git恢复当时被忽略的.env，不将源码默认值冒充历史运行设置。", "",
        "|环节|已提交版本的实现/源码默认|当前采用策略|", "|---|---|---|",
        "|文档处理|支持并默认开启章节/块级LLM增强、人物/关系等产物|默认关闭文档LLM；保留清洗、卷章、关键词、规则实体和原文坐标|",
        "|Embedding|BGE-M3、原文向量|继续BGE-M3原文向量；本轮使用应用同一SiliconFlow实现|",
        "|候选预算|默认dense fetch=40，关键词等多路并集|本地dense fetch=56；原有廉价评分取最多120个重排候选|",
        "|最终排序|多特征规则评分；源码默认关键词优先|新增专用BGE-reranker-v2-m3；weight=1、blend，关闭关键词置顶，仍保留原有多样性选择|",
        "|过滤|源码默认基础评分阈值0.08|本地0.0，避免提前丢掉可被重排识别的证据；这不是重排置信阈值|",
        "|返回数量|源码默认top_k=3，已有可配置接口|本地top_k=10|",
        "|分块|源码默认800/120|本地500/80；本轮实际比较后继续保留，不按全书篇幅自动放大|",
        "|邻块补全|已存在：前三主块的前后原文、本地规则和重叠去重|沿用，属于保留能力；按真实正文量测预算|",
        "|查询与拆分|已存在查询LLM和子问题top-4检索|沿用并完成单独消融；发现错误指代和过度拆分，需要定向修复|",
        "|回答与引用|已有原文约束、JSON结构和引用校验|沿用；本轮新增实际回答核对，没有用检索命中率代替答案正确性|", "",
        "相对上条获批计划，主线和切换标准均保留。实际调整是：本地CPU编码较慢，取得本轮明确外发授权后改用现有SiliconFlow BGE-M3；两种分块统一使用该服务，不混入本地CLS向量。另在比较前修正hp-19/ag-12的不连续引文定位，所有配置共享同一份标注。", "",
        "## 实验口径", "",
        "从两部原始文件重新运行实际预处理入口，显式禁用文档LLM并阻止其客户端创建。500/80共1278个正文块，800/120共782个；规则人物索引块不进入本轮原文主线，保留规则生成的正文元数据和手工别名入口，不读取旧LLM关系索引。38章原文和章节ID与原产物逐项核对相同。", "",
        "分句消除部分行间空白，评测将正文重新定位到所属章的字符映射，校验块来源后统计区间并集。30题使用明确引文（含两条修正），19题仍以旧gold整块为代理，分别统计。hp-19只覆盖梦境的肯定原句才算完整；不能把后续否认摩托车会飞算成正确证据。", "",
        "固定dense=56、keyword_fetch=8、rerank最多120、权重1、阈值0、top10。召回使用精确余弦与Chroma原生过滤，避免近邻重建噪声；不是生产HNSW延迟测试。排序主块与邻块补出的证据分别记录。4K/8K是离线覆盖评测的正文预算，按完整正文段顺序纳入、超额即停止，重叠按实际拼接去重；多路提示重复正文仍占预算，标题和提示词不计入这个正文预算。98次实际回答使用完整检索上下文，没有实施4K/8K截断。", "",
        "MRR@10按与标注范围有交集的主块排名计算；完整覆盖要求所有标注范围均被原文区间并集覆盖。旧块代理可能要求与答案无关的周边文本，不能将其覆盖差异自动解释为答案差异。", "",
        "## 分块与邻块结果", "",
        "以下八行均完整有效，缺分和请求失败均为0。查询LLM关闭。", "",
        "|语料|块/重叠|邻块|MRR@10|主块R10|4K完整覆盖|8K完整覆盖|明确引文8K|旧块代理8K|平均正文字符|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        m = r["metrics"]
        lines.append(f"|{r['book']}|{r['size']}/{r['overlap']}|{'开' if r['expand'] else '关'}|{m['mrr']:.4f}|{m['r10']:.2%}|{m['budget_full']['4000']:.2%}|{m['budget_full']['8000']:.2%}|{m['groups']['exact']['full8k']}/{m['groups']['exact']['n']}|{m['groups']['proxy']['full8k']}/{m['groups']['proxy']['n']}|{m['mean_context_chars']:.0f}|")
    c = decision["chunks_coverage"]
    lines += ["", f"800/120相对500/80（两组均开邻块）：8K完整覆盖按书宏平均差值{c['macro_delta']*100:+.3f}个百分点，配对95%区间[{c['ci95'][0]*100:.2f}, {c['ci95'][1]*100:.2f}]个百分点；{c['improved']}题改善、{c['worsened']}题退步、{c['same']}题持平。区间下界不大于0，保持500/80。分块比较同时改变重叠，不能单独归因于chunk_size。", "",
        "800邻块开/关在8K预算下hp-19改善、hp-16退步：扩展后的前段更长，挤掉排名靠后的时间点证据。500下哈利两组均完整覆盖；美国众神邻块将完整覆盖从17/24提高到22/24，这五题增长全部来自旧块代理，明确引文仍是10/12。邻块有成本和覆盖取舍，不能仅凭代理覆盖声称回答准确率提高。", "",
        "## 查询增强与实际回答", "",
        "固定500/80、邻块开启，开启组复用实际返回的查询计划：12题拆为两路，其余单路。子问题使用非LLM分析和top-4，合并与合成提示调用项目原有函数。", "",
        "|查询增强|语料|MRR@10|主块R10|8K完整覆盖|明确引文8K|旧块代理8K|平均正文字符|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in (("关", base), ("开", query_rows)):
        for r in group:
            m = r["metrics"]
            lines.append(f"|{label}|{r['book']}|{m['mrr']:.4f}|{m['r10']:.2%}|{m['budget_full']['8000']:.2%}|{m['groups']['exact']['full8k']}/{m['groups']['exact']['n']}|{m['groups']['proxy']['full8k']}/{m['groups']['proxy']['n']}|{m['mean_context_chars']:.0f}|")
    lines += ["", "8K完整覆盖关闭47/49、开启48/49。多出的题是ag-24（开篇男人的职业），不是ag-12；ag-12关闭组也能用第九章星期三的叔侄嘱咐和假身份资料回答，单一第十章gold没有记录这条替代证据。", "",
              "49题开启/关闭各生成一份，共98份。均调用官方deepseek-flash、temperature=0.1、非思考模式、输出上限2048；实验SDK和回答自动重试关闭，避免反复取较好结果。服务请求全部成功，但其中一份模型JSON不合法。应用默认回答校验允许一次重试，其恢复率本轮未测。gold答案仅事后使用，不进入模型提示。", "",
              "逐条核对标准和例外保存于answer_audit.json。本次助手审查不是独立人工盲测，且部分旧题有歧义，因此下表描述核心回答完整度，不作为泛化回答准确率。", "",
              "|查询增强|完整核心回答|部分核心回答|证据不足|JSON解析失败|低可信度标记|完整且未标低可信|",
              "|---|---:|---:|---:|---:|---:|---:|",
              f"|关|{grades['off'].get('complete_core_answer',0)}|{grades['off'].get('partial',0)}|{grades['off'].get('insufficient',0)}|0|{blocked['off']}|{usable['off']}|",
              f"|开|{grades['on'].get('complete_core_answer',0)}|{grades['on'].get('partial',0)+grades['on'].get('partial_wrong_referent',0)}|0|{grades['on'].get('json_parse_failure',0)}|{blocked['on']}|{usable['on']}|", "",
              "具体得失：ag-24关闭组未回答职业，开启组正确回答电影制片人；ag-07开启组把星期三的朋友称呼误改为影子的朋友称呼；hp-14开启组额外问各教师的具体魔法，原问题只要求名单；hp-19开启组raw事实答案正确，但引文中的英文引号未转义，实际校验返回内部异常，不能忽略这一失败。", "",
              "两组各14份低可信度标记。98份中22份触发引用匹配失败、5份触发宽泛先验信号、1份JSON解析失败。现有引用匹配仅去空白，对全角/半角标点变化等会拒绝；先验信号如“原著中”“我知道”可能也出现在原文或合理引述中。这里不放宽保护规则；引用和语义支持需要分开校准。", "",
              "保留查询增强现状：关闭在ag-24失去关键可回答事实，未达到逐题无退步的关闭条件；同时开启也有明确退步，所以不宣称查询增强整体提高答案质量。优先后续修复指代主体、约束只拆原问题问到的事项，再校准引用与错误重试，均可独立验证，不需要全库文档LLM。", "",
              "## 各阶段gold统计", "",
              "最终选定500/80、查询增强开、邻块开。下列是邻块前实际候选ID统计；没有把最终返回结果当作重排前召回池。", "",
              "|阶段|有gold交集的题数|完整覆盖标注范围的题数|", "|---|---:|---:|"]
    for stage, label in (("merged_candidates", "合并召回池"), ("rerank_input", "进入重排"),
                         ("post_filter", "过滤后"), ("selected_top_k", "选中的主块（多路时合并各路top4）")):
        any_gold = sum(rec["stage_gold_present"].get(stage, False) for r in query_rows for rec in r["records"].values())
        full = sum(rec["stage_coverage"].get(stage, 0) >= .999999 for r in query_rows for rec in r["records"].values())
        lines.append(f"|{label}|{any_gold}/49|{full}/49|")
    lines += ["|回答原文在离线8K正文预算内|不作为主块排名指标|48/49|", "",
              "合并候选命中gold不等于证据齐全，完整覆盖也不等于答案正确。ag-05的精灵类别没有明确自称，旧gold也未提供类别；ag-07需区分星期三的自报姓名与神祇真名；这些标注问题应在后续独立验证集建立时重标，不用这批调优题宣布普遍最优。", "",
              "## 成本、落地与复现", "",
              f"本轮BGE-M3发送{costs['embedding_texts']:,}条文本、{costs['embedding_chars']:,}字符，{costs['embedding_requests']}次批请求，1024维；专用重排新增{costs['rerank_pairs']:,}对、{costs['rerank_chars']:,}正文字符、{costs['rerank_requests']}次批请求，全部成功且没有重试。此前轮次的840对补分不重复计为本轮新增。", "",
              f"官方查询增强{costs['query']['calls']}次，输入{costs['query']['prompt_tokens']:,}tokens、输出{costs['query']['completion_tokens']:,}tokens，请求时间累计{costs['query']['seconds']:.2f}秒（平均{costs['query']['seconds']/49:.2f}秒）；回答{costs['answer']['calls']}次，输入{costs['answer']['prompt_tokens']:,}tokens、输出{costs['answer']['completion_tokens']:,}tokens。两种分块的文档LLM调用均为0。未读取账单，不估算精确金额；缓存热评测耗时不能当作冷启动服务延迟。", "",
              "生产代码本轮将core/config.py的文档LLM默认改为false，并同步.env.example；本地.env原已关闭文档LLM、采用重排和500/80，查询开关继续true。重排模块及其配置相对HEAD的变化包含此前轮次，不冒充全部是本轮新增。", "",
              "正式chroma_db指纹一致，已有processed文件未重写。旧库仍可能包含和消费旧的LLM字段；当前开关影响新建/更新语料，不能把它描述为已清除全库旧产物。没有显著更好的分块配置，所以未触发正式重建。已有运行进程需重启后读取新默认。", "",
              "建议采用的无密钥参数见selected_profile.env。本次不创建提交，不清理其他未提交修改。", "",
              "复现：在项目虚拟环境运行eval/runners/evaluate_lightweight_scheme.py，阶段依次为prepare、evaluate、fill-rerank、evaluate、decide、query、evaluate-query、fill-rerank、evaluate-query、answers；已有请求和完整向量缓存均复用，失败/未完成请求不自动重发。prepare仅在重新冻结输入时使用，不能用于重置服务调用预算。复核answer_audit.json后运行eval/runners/report_lightweight_scheme.py生成本报告。", "",
              f"本轮新增8项单元测试，覆盖源文本定位、邻块与主块命中分离、实际重叠长度、多路重复证据预算、覆盖单调性、宏平均配对以及拒绝不完整实验。全套{test_passed.group(1)}项测试通过，Ruff检查通过；完整记录见tests_final.log和lint.log。报告生成还验证98份回答的上下文指纹均与最终检索结果一致。原始数据为prepared.json、retrieval.json、query_plans.json、query_results.json、answers.json、answer_audit.json、summary.json及各attempts.json。", "",
              "本轮边界：两部书49题，现有调优题，没有留出集；未比较late chunking、更高维模型、全库自动分块，也未衡量生产HNSW并发性能。停止重度文档处理的依据包含上一轮已有产物有效消融和新生成质量失败，本轮进一步验证的是实际轻量流水线；不是证明全部预处理都无用。", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
