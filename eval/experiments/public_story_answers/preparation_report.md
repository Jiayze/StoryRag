# 991题四组回答对照冻结清单

全部991题、200个context，四组共3964个逻辑回答。正式邻文意图基线为raw800/neighbors/8K；
候选raw800/neighbors分别使用8K、12K、16K正文预算。
选块来自既有离线对照，gold和官方答案只保留本地评分，不传入任何回答请求。

目的地：https://api.deepseek.com；模型：deepseek-flash；temperature=0.1、max_tokens=2048、reasoning_effort=none。
实际唯一payload：2,833；缓存相同输入复用。回答请求上限2,833，保守上限3964次。
完整消息正文输入字符合计：44,108,220；未去重四组合计：57,370,011。
累计输出上限：5,801,984 tokens；每次最多2048；保守3964次上限8,118,272。
新增embedding、rerank、文档LLM处理请求均为0。失败即停、不自动重试；授权前默认只读缓存。

主指标core_correct_and_supported由独立盲审确定；自动F1或通过引用校验不能冒充该主指标。
官方中文qa_f1使用jieba分词、官方首行/“问题：”截断规则，保留原代码逻辑；缺依赖即停止评分。
F1按最终交付response.answer计算，guard前model_answer另列诊断。原应用guard可能接受跨不连续片段拼接的引用，
额外本地原文坐标审计会记source_locations_valid=false；本轮保持原交付规则，不新增阻断。
盲审核心正确且有据、引用支持答案、引用来源有效分别统计，不能把guard放行当作证据有效。
筛选与回答使用同一991题，不声称留出泛化效果。

manifest SHA256：`a32be9a82fe25226cf8443c789c2d12e171bc3c21ebd94314a7f42f25d6b4424`。
