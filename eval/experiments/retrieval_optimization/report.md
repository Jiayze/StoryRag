# 检索优化实验

使用现有题集调优，未划分留出集。检索指标不等于回答准确率。
top-k=10，同时报告 R@3；R@k 表示至少一个标注证据块命中。重排异常或题目异常的行无效。
生产库只被复制，实验在副本/内存集合中执行。延迟包含缓存影响，不作为线上延迟结论。

## 排序收益（五部语料等权均值）

|方案|MRR|R@3|R@10|有效行数|
|---|---:|---:|---:|---:|
|rerank=False,priority=True,threshold=0.08|0.3947|42.8|61.0|5/5|
|rerank=False,priority=False,threshold=0.08|0.4529|49.5|70.9|5/5|
|rerank=True,priority=True,threshold=0.08|0.5010|57.6|69.3|5/5|
|rerank=True,priority=False,threshold=0.08|0.7545|82.6|88.3|5/5|
|rerank=True,priority=False,threshold=0.0|0.7629|83.4|89.2|5/5|
|rerank=True,priority=False,threshold=0.0,top_n=80|0.7545|82.6|88.3|5/5|
|rerank=True,priority=False,threshold=0.0,top_n=120|0.7629|83.4|89.2|5/5|
|rerank=True,priority=False,threshold=0.0,top_n=200|0.7629|83.4|89.2|5/5|

## 当前未命中题的阶段归因

|语料|题号|题型|首次缺失阶段|问题|
|---|---|---|---|---|
|魔戒|lotr-16|detail|selected_top_k|山姆用什么东西约束咕鲁，防止他逃走？|
|魔戒|lotr-18|event|selected_top_k|山姆在“香料和炖兔子”一节里让咕鲁去做什么事？|
|败犬女主太多啦!|mk-08|detail|selected_top_k|八奈见在美食区一手拉面一手霜淇淋，她拿霜淇淋来代替什么？|
|败犬女主太多啦!|mk-16|detail|merged_candidates|烧盐柠檬在学校里同时属于哪两个社团？|
|败犬女主太多啦!|mk-20|detail|merged_candidates|八奈见杏菜写在社刊上的小说叫什么名字？温水读完后的评价是什么？|
|败犬女主太多啦!|mk-24|emotion|selected_top_k|八奈见在浴室聊到草介后，为什么默默按住小腹说要努力减重？|
|美国众神|ag-12|detail|merged_candidates|影子在湖畔镇使用的化名是什么？他对外要怎么说自己和星期三的关系？|
|冰与火之歌|asoaif-11|detail|merged_candidates|白典中“鲜红底色上十个黑色小球”的纹章属于哪位御林铁卫？他的外号是什么？|

## 确定排序方案的 gold 阶段统计

原文 dense fetch_k=56，rerank_top_n=120，关闭关键词优先和粗排阈值。

|阶段|命中题数 / 总题数|
|---|---:|
|merged_candidates|117 / 121|
|pre_rerank|117 / 121|
|rerank_input|117 / 121|
|post_filter|117 / 121|
|selected_top_k|113 / 121|
|final_output|113 / 121|

## ranking

|语料|方案|n|MRR|R@3|R@10|合并池召回|重排输入召回|有效|
|---|---|---:|---:|---:|---:|---:|---:|---|
|哈利波特|rerank=False,priority=True,threshold=0.08|25|0.5301|60.0|84.0|100.0|0.0|True|
|哈利波特|rerank=False,priority=False,threshold=0.08|25|0.5688|60.0|88.0|100.0|0.0|True|
|哈利波特|rerank=True,priority=True,threshold=0.08|25|0.6717|84.0|88.0|100.0|100.0|True|
|哈利波特|rerank=True,priority=False,threshold=0.08|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|rerank=True,priority=False,threshold=0.0|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|rerank=True,priority=False,threshold=0.0,top_n=80|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|rerank=True,priority=False,threshold=0.0,top_n=120|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|rerank=True,priority=False,threshold=0.0,top_n=200|25|0.7678|88.0|100.0|100.0|100.0|True|
|魔戒|rerank=False,priority=True,threshold=0.08|24|0.4312|41.7|66.7|95.8|0.0|True|
|魔戒|rerank=False,priority=False,threshold=0.08|24|0.4813|50.0|66.7|95.8|0.0|True|
|魔戒|rerank=True,priority=True,threshold=0.08|24|0.6024|66.7|83.3|95.8|95.8|True|
|魔戒|rerank=True,priority=False,threshold=0.08|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|rerank=True,priority=False,threshold=0.0|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|rerank=True,priority=False,threshold=0.0,top_n=80|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|rerank=True,priority=False,threshold=0.0,top_n=120|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|rerank=True,priority=False,threshold=0.0,top_n=200|24|0.7812|83.3|87.5|95.8|95.8|True|
|败犬女主太多啦!|rerank=False,priority=True,threshold=0.08|24|0.2085|20.8|33.3|87.5|0.0|True|
|败犬女主太多啦!|rerank=False,priority=False,threshold=0.08|24|0.2827|29.2|58.3|87.5|0.0|True|
|败犬女主太多啦!|rerank=True,priority=True,threshold=0.08|24|0.3150|33.3|45.8|87.5|87.5|True|
|败犬女主太多啦!|rerank=True,priority=False,threshold=0.08|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|rerank=True,priority=False,threshold=0.0|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|rerank=True,priority=False,threshold=0.0,top_n=80|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|rerank=True,priority=False,threshold=0.0,top_n=120|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|rerank=True,priority=False,threshold=0.0,top_n=200|24|0.6090|70.8|79.2|87.5|87.5|True|
|美国众神|rerank=False,priority=True,threshold=0.08|24|0.4493|54.2|62.5|91.7|0.0|True|
|美国众神|rerank=False,priority=False,threshold=0.08|24|0.4804|50.0|75.0|91.7|0.0|True|
|美国众神|rerank=True,priority=True,threshold=0.08|24|0.5312|58.3|62.5|91.7|91.7|True|
|美国众神|rerank=True,priority=False,threshold=0.08|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|rerank=True,priority=False,threshold=0.0|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|rerank=True,priority=False,threshold=0.0,top_n=80|24|0.8125|87.5|87.5|91.7|87.5|True|
|美国众神|rerank=True,priority=False,threshold=0.0,top_n=120|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|rerank=True,priority=False,threshold=0.0,top_n=200|24|0.8542|91.7|91.7|91.7|91.7|True|
|冰与火之歌|rerank=False,priority=True,threshold=0.08|24|0.3546|37.5|58.3|87.5|0.0|True|
|冰与火之歌|rerank=False,priority=False,threshold=0.08|24|0.4514|58.3|66.7|87.5|0.0|True|
|冰与火之歌|rerank=True,priority=True,threshold=0.08|24|0.3844|45.8|66.7|87.5|87.5|True|
|冰与火之歌|rerank=True,priority=False,threshold=0.08|24|0.7604|79.2|83.3|87.5|87.5|True|
|冰与火之歌|rerank=True,priority=False,threshold=0.0|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|rerank=True,priority=False,threshold=0.0,top_n=80|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|rerank=True,priority=False,threshold=0.0,top_n=120|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|rerank=True,priority=False,threshold=0.0,top_n=200|24|0.8021|83.3|87.5|87.5|87.5|True|

## ablation 五部语料等权均值

|方案|MRR|R@3|R@10|合并池召回|有效行数|
|---|---:|---:|---:|---:|---:|
|vector=0,keyword=0,rerank=0|0.7629|83.4|89.2|92.5|5/5|
|vector=0,keyword=0,rerank=1|0.7316|79.3|87.5|92.5|5/5|
|vector=0,keyword=1,rerank=0|0.7637|83.4|90.0|93.3|5/5|
|vector=0,keyword=1,rerank=1|0.7399|80.1|88.3|93.3|5/5|
|vector=1,keyword=0,rerank=0|0.7346|81.0|83.4|87.6|5/5|
|vector=1,keyword=0,rerank=1|0.7159|77.6|81.8|87.6|5/5|
|vector=1,keyword=1,rerank=0|0.7348|80.1|84.3|88.4|5/5|
|vector=1,keyword=1,rerank=1|0.7242|78.5|82.6|88.4|5/5|

vector / keyword / rerank 分别控制向量表示、关键词过滤文本、重排输入。
最终输出和粗排特征始终使用原文。已修复持久化实体列表被按单字展开的问题；
ablation_legacy.json 保留修复前结果，仅用于追溯，不作为正确富化的评估。


## ablation

|语料|方案|n|MRR|R@3|R@10|合并池召回|重排输入召回|有效|
|---|---|---:|---:|---:|---:|---:|---:|---|
|哈利波特|vector=0,keyword=0,rerank=0|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|vector=0,keyword=0,rerank=1|25|0.7298|88.0|100.0|100.0|100.0|True|
|哈利波特|vector=0,keyword=1,rerank=0|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|vector=0,keyword=1,rerank=1|25|0.7298|88.0|100.0|100.0|100.0|True|
|哈利波特|vector=1,keyword=0,rerank=0|25|0.7167|84.0|88.0|88.0|88.0|True|
|哈利波特|vector=1,keyword=0,rerank=1|25|0.6933|84.0|84.0|88.0|88.0|True|
|哈利波特|vector=1,keyword=1,rerank=0|25|0.7167|84.0|88.0|88.0|88.0|True|
|哈利波特|vector=1,keyword=1,rerank=1|25|0.6933|84.0|84.0|88.0|88.0|True|
|魔戒|vector=0,keyword=0,rerank=0|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|vector=0,keyword=0,rerank=1|24|0.8000|79.2|91.7|95.8|95.8|True|
|魔戒|vector=0,keyword=1,rerank=0|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|vector=0,keyword=1,rerank=1|24|0.8000|79.2|91.7|95.8|95.8|True|
|魔戒|vector=1,keyword=0,rerank=0|24|0.7917|83.3|83.3|91.7|91.7|True|
|魔戒|vector=1,keyword=0,rerank=1|24|0.8229|83.3|87.5|91.7|91.7|True|
|魔戒|vector=1,keyword=1,rerank=0|24|0.7917|83.3|83.3|91.7|91.7|True|
|魔戒|vector=1,keyword=1,rerank=1|24|0.8229|83.3|87.5|91.7|91.7|True|
|败犬女主太多啦!|vector=0,keyword=0,rerank=0|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|vector=0,keyword=0,rerank=1|24|0.6125|66.7|70.8|87.5|87.5|True|
|败犬女主太多啦!|vector=0,keyword=1,rerank=0|24|0.6132|70.8|83.3|91.7|91.7|True|
|败犬女主太多啦!|vector=0,keyword=1,rerank=1|24|0.6542|70.8|75.0|91.7|91.7|True|
|败犬女主太多啦!|vector=1,keyword=0,rerank=0|24|0.6125|75.0|79.2|87.5|87.5|True|
|败犬女主太多啦!|vector=1,keyword=0,rerank=1|24|0.6125|66.7|70.8|87.5|87.5|True|
|败犬女主太多啦!|vector=1,keyword=1,rerank=0|24|0.6137|70.8|83.3|91.7|91.7|True|
|败犬女主太多啦!|vector=1,keyword=1,rerank=1|24|0.6542|70.8|75.0|91.7|91.7|True|
|美国众神|vector=0,keyword=0,rerank=0|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|vector=0,keyword=0,rerank=1|24|0.8038|83.3|91.7|91.7|91.7|True|
|美国众神|vector=0,keyword=1,rerank=0|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|vector=0,keyword=1,rerank=1|24|0.8038|83.3|91.7|91.7|91.7|True|
|美国众神|vector=1,keyword=0,rerank=0|24|0.8333|87.5|87.5|91.7|91.7|True|
|美国众神|vector=1,keyword=0,rerank=1|24|0.7969|83.3|87.5|91.7|91.7|True|
|美国众神|vector=1,keyword=1,rerank=0|24|0.8333|87.5|87.5|91.7|91.7|True|
|美国众神|vector=1,keyword=1,rerank=1|24|0.7969|83.3|87.5|91.7|91.7|True|
|冰与火之歌|vector=0,keyword=0,rerank=0|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|vector=0,keyword=0,rerank=1|24|0.7118|79.2|83.3|87.5|87.5|True|
|冰与火之歌|vector=0,keyword=1,rerank=0|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|vector=0,keyword=1,rerank=1|24|0.7118|79.2|83.3|87.5|87.5|True|
|冰与火之歌|vector=1,keyword=0,rerank=0|24|0.7188|75.0|79.2|79.2|79.2|True|
|冰与火之歌|vector=1,keyword=0,rerank=1|24|0.6539|70.8|79.2|79.2|79.2|True|
|冰与火之歌|vector=1,keyword=1,rerank=0|24|0.7188|75.0|79.2|79.2|79.2|True|
|冰与火之歌|vector=1,keyword=1,rerank=1|24|0.6539|70.8|79.2|79.2|79.2|True|

## context 五部语料等权均值

|方案|MRR|R@3|R@10|合并池召回|有效行数|
|---|---:|---:|---:|---:|---:|
|chapter_index=0,locator_rerank=0|0.7629|83.4|89.2|92.5|5/5|
|chapter_index=0,locator_rerank=0,fetch_k=56|0.8001|87.6|93.3|96.7|5/5|
|chapter_index=0,locator_rerank=1|0.7436|83.4|89.2|92.5|5/5|
|chapter_index=1,locator_rerank=0|0.7638|83.4|90.0|93.3|5/5|
|chapter_index=1,locator_rerank=1|0.7519|84.3|90.0|93.3|5/5|

## context

|语料|方案|n|MRR|R@3|R@10|合并池召回|重排输入召回|有效|
|---|---|---:|---:|---:|---:|---:|---:|---|
|哈利波特|chapter_index=0,locator_rerank=0|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|chapter_index=0,locator_rerank=0,fetch_k=56|25|0.7478|88.0|100.0|100.0|100.0|True|
|哈利波特|chapter_index=0,locator_rerank=1|25|0.7844|88.0|100.0|100.0|100.0|True|
|哈利波特|chapter_index=1,locator_rerank=0|25|0.7678|88.0|100.0|100.0|100.0|True|
|哈利波特|chapter_index=1,locator_rerank=1|25|0.7844|88.0|100.0|100.0|100.0|True|
|魔戒|chapter_index=0,locator_rerank=0|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|chapter_index=0,locator_rerank=0,fetch_k=56|24|0.8208|87.5|91.7|100.0|100.0|True|
|魔戒|chapter_index=0,locator_rerank=1|24|0.7951|87.5|91.7|95.8|95.8|True|
|魔戒|chapter_index=1,locator_rerank=0|24|0.7812|83.3|87.5|95.8|95.8|True|
|魔戒|chapter_index=1,locator_rerank=1|24|0.7951|87.5|91.7|95.8|95.8|True|
|败犬女主太多啦!|chapter_index=0,locator_rerank=0|24|0.6090|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|chapter_index=0,locator_rerank=0,fetch_k=56|24|0.6507|75.0|83.3|91.7|91.7|True|
|败犬女主太多啦!|chapter_index=0,locator_rerank=1|24|0.6000|70.8|79.2|87.5|87.5|True|
|败犬女主太多啦!|chapter_index=1,locator_rerank=0|24|0.6137|70.8|83.3|91.7|91.7|True|
|败犬女主太多啦!|chapter_index=1,locator_rerank=1|24|0.6417|75.0|83.3|91.7|91.7|True|
|美国众神|chapter_index=0,locator_rerank=0|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|chapter_index=0,locator_rerank=0,fetch_k=56|24|0.8958|95.8|95.8|95.8|95.8|True|
|美国众神|chapter_index=0,locator_rerank=1|24|0.8264|91.7|91.7|91.7|91.7|True|
|美国众神|chapter_index=1,locator_rerank=0|24|0.8542|91.7|91.7|91.7|91.7|True|
|美国众神|chapter_index=1,locator_rerank=1|24|0.8264|91.7|91.7|91.7|91.7|True|
|冰与火之歌|chapter_index=0,locator_rerank=0|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|chapter_index=0,locator_rerank=0,fetch_k=56|24|0.8854|91.7|95.8|95.8|95.8|True|
|冰与火之歌|chapter_index=0,locator_rerank=1|24|0.7118|79.2|83.3|87.5|87.5|True|
|冰与火之歌|chapter_index=1,locator_rerank=0|24|0.8021|83.3|87.5|87.5|87.5|True|
|冰与火之歌|chapter_index=1,locator_rerank=1|24|0.7118|79.2|83.3|87.5|87.5|True|

## chunks

|语料|方案|n|MRR|R@3|R@10|合并池召回|重排输入召回|有效|
|---|---|---:|---:|---:|---:|---:|---:|---|
|哈利波特|size=500,overlap=120|25|0.7960|88.0|96.0|100.0|100.0|True|
|哈利波特|size=800,overlap=120|25|0.8778|96.0|100.0|100.0|100.0|True|
|哈利波特|size=1200,overlap=120|25|0.8350|92.0|100.0|100.0|100.0|True|
|哈利波特|size=1600,overlap=120|25|0.8397|92.0|100.0|100.0|100.0|True|
|哈利波特|size=2400,overlap=120|25|0.8090|88.0|100.0|100.0|100.0|True|
|败犬女主太多啦!|size=500,overlap=120|24|0.7039|83.3|95.8|95.8|95.8|True|
|败犬女主太多啦!|size=800,overlap=120|24|0.5775|75.0|83.3|95.8|95.8|True|
|败犬女主太多啦!|size=1200,overlap=120|24|0.7205|79.2|91.7|95.8|95.8|True|
|败犬女主太多啦!|size=1600,overlap=120|24|0.7785|79.2|95.8|100.0|100.0|True|
|败犬女主太多啦!|size=2400,overlap=120|24|0.7705|83.3|100.0|100.0|100.0|True|

完整原文证据覆盖（重叠区间去重，避免大小变化造成 any-hit 口径虚高）：

|语料|大小|块数|完整证据 MRR|完整证据@3|完整证据@10|
|---|---:|---:|---:|---:|---:|
|哈利波特|500|432|0.6480|76.0|84.0|
|哈利波特|800|239|0.8071|84.0|96.0|
|哈利波特|1200|153|0.8017|88.0|100.0|
|哈利波特|1600|111|0.7930|84.0|96.0|
|哈利波特|2400|74|0.7790|84.0|100.0|
|败犬女主太多啦!|500|2499|0.4078|54.2|66.7|
|败犬女主太多啦!|800|1409|0.3775|50.0|62.5|
|败犬女主太多啦!|1200|902|0.6788|75.0|87.5|
|败犬女主太多啦!|1600|675|0.7785|79.2|95.8|
|败犬女主太多啦!|2400|476|0.7288|79.2|95.8|

## late chunking

```json
{
  "corpus": "哈利波特",
  "questions": [
    "hp-01",
    "hp-02",
    "hp-04",
    "hp-18",
    "hp-19",
    "hp-21",
    "hp-22",
    "hp-23",
    "hp-24"
  ],
  "chapters": [
    "第2章 悄悄消失的玻璃",
    "第4章 钥匙保管员",
    "第1章 大难不死的男孩"
  ],
  "chunks": 34,
  "window_tokens": 4096,
  "overlap_tokens": 1024,
  "windows": 6,
  "mapping_methods": {
    "hp-01": "gold_evidence",
    "hp-02": "gold_evidence",
    "hp-04": "gold_evidence",
    "hp-18": "gold_evidence",
    "hp-19": "source_chunk_fallback",
    "hp-21": "gold_evidence",
    "hp-22": "gold_evidence",
    "hp-23": "gold_evidence",
    "hp-24": "source_chunk_fallback"
  },
  "scope": "限定三章内的 dense 召回，不能外推全书或全库",
  "results": {
    "independent_cls": {
      "n": 9,
      "mrr": 0.8333333333333334,
      "ranks": {
        "hp-01": 1,
        "hp-02": 1,
        "hp-04": 2,
        "hp-18": 1,
        "hp-19": 1,
        "hp-21": 2,
        "hp-22": 1,
        "hp-23": 1,
        "hp-24": 2
      },
      "r1": 66.66666666666666,
      "r3": 100.0,
      "r5": 100.0,
      "r10": 100.0,
      "r40": 100.0,
      "evidence_mrr": 0.7222222222222222,
      "evidence_full_recall": {
        "1": 55.55555555555556,
        "3": 88.88888888888889,
        "5": 88.88888888888889,
        "10": 88.88888888888889
      }
    },
    "independent_mean": {
      "n": 9,
      "mrr": 0.332034632034632,
      "ranks": {
        "hp-01": 15,
        "hp-02": 1,
        "hp-04": 7,
        "hp-18": 5,
        "hp-19": 3,
        "hp-21": 5,
        "hp-22": 22,
        "hp-23": 2,
        "hp-24": 2
      },
      "r1": 11.11111111111111,
      "r3": 44.44444444444444,
      "r5": 66.66666666666666,
      "r10": 77.77777777777779,
      "r40": 100.0,
      "evidence_mrr": 0.26402116402116405,
      "evidence_full_recall": {
        "1": 11.11111111111111,
        "3": 33.33333333333333,
        "5": 55.55555555555556,
        "10": 66.66666666666666
      }
    },
    "late_mean": {
      "n": 9,
      "mrr": 0.32659040547929435,
      "ranks": {
        "hp-01": 2,
        "hp-02": 27,
        "hp-04": 13,
        "hp-18": 1,
        "hp-19": 11,
        "hp-21": 1,
        "hp-22": 9,
        "hp-23": 12,
        "hp-24": 25
      },
      "r1": 22.22222222222222,
      "r3": 33.33333333333333,
      "r5": 33.33333333333333,
      "r10": 44.44444444444444,
      "r40": 100.0,
      "evidence_mrr": 0.29012345679012347,
      "evidence_full_recall": {
        "1": 22.22222222222222,
        "3": 33.33333333333333,
        "5": 33.33333333333333,
        "10": 44.44444444444444
      }
    }
  }
}
```
