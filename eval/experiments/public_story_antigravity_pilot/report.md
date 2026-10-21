# Antigravity真实回答小试验

已生成12个回答，已评分12个。
4题三预算12个回答；同模型生成和评分，不能视为人工金标准或991题准确率。CLI无输出token硬上限。

|题号|方案|交付F1|核心正确且有据|引用坐标有效|待复核|
|---|---|---:|---|---|---|
|clongeval-00e6736e-1781-4aae-9604-940e72da672f|baseline8k|0.308|True|True|False|
|clongeval-00e6736e-1781-4aae-9604-940e72da672f|candidate12k|0.286|True|True|False|
|clongeval-00e6736e-1781-4aae-9604-940e72da672f|candidate16k|0.000|True|False|False|
|clongeval-0022b06e-4ddf-45f6-a43b-923a8fe40807|baseline8k|0.571|True|True|False|
|clongeval-0022b06e-4ddf-45f6-a43b-923a8fe40807|candidate12k|0.580|True|True|False|
|clongeval-0022b06e-4ddf-45f6-a43b-923a8fe40807|candidate16k|0.535|True|True|False|
|clongeval-00bc0919-1869-448c-91e1-a322bb43832c|baseline8k|0.591|True|True|False|
|clongeval-00bc0919-1869-448c-91e1-a322bb43832c|candidate12k|0.634|True|True|False|
|clongeval-00bc0919-1869-448c-91e1-a322bb43832c|candidate16k|0.429|True|True|False|
|clongeval-0237d48e-1db7-4aaa-b1e9-ddab5dfdb1e2|baseline8k|0.187|True|True|False|
|clongeval-0237d48e-1db7-4aaa-b1e9-ddab5dfdb1e2|candidate12k|0.452|True|True|False|
|clongeval-0237d48e-1db7-4aaa-b1e9-ddab5dfdb1e2|candidate16k|0.217|True|True|False|

按预算汇总（各4题）：

|正文预算|交付F1平均|模型判核心正确且有据|本地引用坐标有效|
|---|---:|---:|---:|
|baseline8k|41.44%|4/4|4/4|
|candidate12k|48.78%|4/4|4/4|
|candidate16k|29.52%|4/4|3/4|

主agent AI复核4个8K回答及异常16K回答，共5/12。异常16K回答核心内容匹配参考答案，但有一条引文无法定位。原应用guard在答案首行加低可信度告警，官方F1只取首行，因此该项F1为0；不能据此判断核心答案错误。模型同时判该回答的引用未覆盖全部断言。

24次请求全部完成，正确模型、无工具活动；DeepSeek请求0。首答单元素数组仅本地解除封装恢复，不重发。21项离线测试通过。本轮4题用于验证执行链路和发现具体问题，不能选择最佳预算或推断991题准确率。
