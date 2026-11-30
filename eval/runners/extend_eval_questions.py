"""向 eval/questions/<语料>.json 追加「地点题 / 情感题」，让题型分布覆盖完整。

为什么要补：初版 105 题以 detail / event / causal 为主，location 与 emotion 太少，
按题型切片统计时这两类样本量不足以支撑结论。这里按语料补齐，每题依旧带
chunk_id 与原文证据，与其它题目同结构、同判分标准。

用法::

    python eval/runners/extend_eval_questions.py        # 追加（已存在同 id 则跳过）
    python eval/runners/extend_eval_questions.py --check  # 只校验不写盘
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

QUESTIONS_DIR = Path(__file__).resolve().parents[2] / "eval" / "questions"

NEW_QUESTIONS: dict[str, list[dict]] = {
    "哈利波特": [
        {
            "id": "hp-22",
            "question": "弗农·德思礼先生在哪家公司做主管？这家公司生产什么？",
            "question_type": "location",
            "gold_answer": "在一家名叫格朗宁的公司做主管，公司生产钻机。",
            "gold_chunk_id": "chunk_cdc9f110644c7d9d9ba8f229",
            "gold_evidence": "弗农·德思札先生在一家名叫格朗宁的公司做主管,公司生产钻机",
            "chapter": "第1章 大难不死的男孩",
            "volume": "",
        },
        {
            "id": "hp-23",
            "question": "哈利收到的那封霍格沃茨录取信，信封上的收件地址写的是什么？",
            "question_type": "location",
            "gold_answer": "「大海，礁石上的小屋，地板上，哈利·波特先生收」，用翠绿色墨水写在淡黄色信封上。",
            "gold_chunk_id": "chunk_d75aa9ba48e0cf5c6d68e200",
            "gold_evidence": "上边用翠绿色墨水写着:大海,礁石上的小屋,地板上,哈利·波特先生收",
            "chapter": "第4章 钥匙保管员",
            "volume": "",
        },
        {
            "id": "hp-24",
            "question": "佩妮姨妈说费格太太不能来接哈利时，达力和哈利各自是什么反应？",
            "question_type": "emotion",
            "gold_answer": "达力吓得张口结舌，哈利却高兴得心里怦怦直跳——因为哈利讨厌费格太太满屋子卷心菜味的房子。",
            "gold_chunk_id": "chunk_ce2fea283e45d285fb13bb78",
            "gold_evidence": "达力吓得张口结舌,哈利却高兴得心里怦怦直跳...哈利讨厌费格太太住的地方,满屋子都是卷心菜味",
            "chapter": "第2章 悄悄消失的玻璃",
            "volume": "",
        },
        {
            "id": "hp-25",
            "question": "万圣节前夜巨怪事件之后，麦格教授的情绪是什么样的？",
            "question_type": "emotion",
            "gold_answer": "她极其愤怒——哈利从未见过她这么生气，嘴唇煞白，声音里带着冷冰冰的愤怒，责问他们到底在玩什么鬼把戏。",
            "gold_chunk_id": "chunk_6cf49351d0e4fa790a20a083",
            "gold_evidence": "哈利从未见过她这么生气的样子。她的嘴唇煞白...你们到底在玩什么鬼把戏?麦格教授说,声音里带着冷冰冰的愤怒",
            "chapter": "第10章 万圣节前夜",
            "volume": "",
        },
    ],
    "魔戒": [
        {
            "id": "lotr-22",
            "question": "佛罗多说自己必须去哪里、把魔戒丢进什么地方？",
            "question_type": "location",
            "gold_answer": "必须前往葛哥洛斯盆地，找到火之山（末日火山），把魔戒丢进末日裂隙中。",
            "gold_chunk_id": "chunk_87b276e496f7eeb61d822b6f",
            "gold_evidence": "我准备要前往葛哥洛斯盆地,我必须要找到火之山,并且将这东西丢进末日裂隙中",
            "chapter": "第五节 西方之窗",
            "volume": "",
        },
        {
            "id": "lotr-23",
            "question": "树胡的歌谣里说，矮人居住在哪里？",
            "question_type": "location",
            "gold_answer": "矮人在黑暗的地底挖洞居住。",
            "gold_chunk_id": "chunk_be208882467f692c2ea958ec",
            "gold_evidence": "矮人在黑暗的地底挖洞居住;大地所生的树人和山脉一样年长",
            "chapter": "第四节 树胡(1)",
            "volume": "",
        },
        {
            "id": "lotr-24",
            "question": "山姆为什么说他更讨厌「新的史麦戈」而不是原来的咕鲁？",
            "question_type": "emotion",
            "gold_answer": "因为史麦戈讨好人的样子让人看了很不忍心，山姆却更怀疑这个生物，比起原来的咕鲁更讨厌它。",
            "gold_chunk_id": "chunk_b861e3eb427c571bd4433542",
            "gold_evidence": "山姆几乎不对他说话,他更怀疑眼前的这个生物,比起原来的咕鲁,他更讨厌这个新的史麦戈",
            "chapter": "第一节 驯服史麦戈",
            "volume": "",
        },
    ],
    "冰与火之歌": [
        {
            "id": "asoaif-22",
            "question": "葛欧得·古柏勒的居城位于哪里？大威克岛在铁群岛中地位如何？",
            "question_type": "location",
            "gold_answer": "居城位于坚石山，那是全岛离淹神的国度最遥远的地方；大威克岛是铁群岛中最大的岛屿。",
            "gold_chunk_id": "chunk_6301aa42ae92d99ec87c22b9",
            "gold_evidence": "大威克岛是铁群岛中最大的岛屿...他的居城位于坚石山,那是全岛离淹神的国度最遥远的地方",
            "chapter": "第1章 先知",
            "volume": "卷四 群鸦的盛宴",
        },
        {
            "id": "asoaif-23",
            "question": "席恩·葛雷乔伊从小在哪个地方长大，是谁的养子？",
            "question_type": "location",
            "gold_answer": "从小在临冬城长大，是艾德·史塔克的养子。",
            "gold_chunk_id": "chunk_633b89b459d682b45f0402c2",
            "gold_evidence": "席恩·葛雷乔伊从小在临冬城长大,乃艾德·史塔克的养子",
            "chapter": "第17章 瑟曦",
            "volume": "卷四 群鸦的盛宴",
        },
        {
            "id": "asoaif-24",
            "question": "阿莎的母亲在岛上最后几年里，夜里会在各个大厅中做什么？",
            "question_type": "emotion",
            "gold_answer": "她一直失眠，夜里拿着蜡烛在各处大厅游荡，尖叫着寻找儿子们，呼唤马伦、罗德利克和「我的宝贝」席恩。",
            "gold_chunk_id": "chunk_b16fbb7141628b5891a724f3",
            "gold_evidence": "晚上会在各个大厅中夜游,拿着蜡烛寻找儿子们。马伦?她会尖叫着呼唤,罗德利克,你在哪儿?席恩,我的宝贝,来妈妈这儿",
            "chapter": "第11章 海怪之女",
            "volume": "卷四 群鸦的盛宴",
        },
    ],
    "美国众神": [
        {
            "id": "ag-22",
            "question": "星期三把影子安置在哪个镇子躲避追捕？",
            "question_type": "location",
            "gold_answer": "湖畔镇。星期三说待在湖畔镇就可以逃脱他们的视线，在大城市里不出一分钟就会被嗅到。",
            "gold_chunk_id": "chunk_2483ce66e033314f358b81f1",
            "gold_evidence": "别跟我耍嘴皮子,孩子。待在湖畔镇,你就可以逃脱他们的视线...如果是在哪个大城市,不出一分钟,他们就能嗅到你",
            "chapter": "第十章",
            "volume": "",
        },
        {
            "id": "ag-23",
            "question": "劳拉说「当个死人是很难受的」，她解释死人为什么只在晚上出来活动？",
            "question_type": "emotion",
            "gold_answer": "因为在黑暗中，死人更容易被别人看作活人；而她不想只被误认为活人，她想真正活过来。",
            "gold_chunk_id": "chunk_1bc5d486a3bb6e3e369f3807",
            "gold_evidence": "知道为什么死人只在晚上出来活动吗,狗狗?因为在黑暗中,它们更容易被别人看作活人。我不想只被别人误认为活人,我想真正活过来",
            "chapter": "第六章",
            "volume": "",
        },
        {
            "id": "ag-24",
            "question": "开篇那个花钱的男人自称是什么职业？他自认为对什么一清二楚？",
            "question_type": "detail",
            "gold_answer": "他是一名电影制片人；他自认为对妓女这类女人的伎俩一清二楚。",
            "gold_chunk_id": "chunk_ef97b132eab505a6d23a7a75",
            "gold_evidence": "她不过是个站街的妓女,而他则是一名电影制片人,对她们这些女人的伎俩一清二楚",
            "chapter": "第一部 影子 第一章",
            "volume": "第一部",
        },
    ],
    "败犬女主太多啦!": [
        {
            "id": "mk-22",
            "question": "温水佳树就读于哪所学校的哪个班级？",
            "question_type": "location",
            "gold_answer": "市立桃园国中 2 年 3 班。",
            "gold_chunk_id": "chunk_442aca94844768ac25a4f211",
            "gold_evidence": "市立桃园国中2年3班。返校日的教室中,充满了学生们与同学再会而兴奋不已的喧嚣",
            "chapter": "第二卷 Intermission 一旦真的发生,和想像中不同",
            "volume": "第二卷",
        },
        {
            "id": "mk-23",
            "question": "烧盐柠檬的祖母一个人住在哪里？她为什么不觉得寂寞？",
            "question_type": "location",
            "gold_answer": "住在山里。她说这年头有网络，不觉得哪里不方便，而且孙女也会像这样带客人来。",
            "gold_chunk_id": "chunk_4e88381b6b295708fbeb9614",
            "gold_evidence": "不过婆婆一个人在山里生活,不寂寞吗?这年头有网路,不觉得哪里不方便。而且孙女也会像这样带客人来",
            "chapter": "第二卷 ~第三败~唯独没被甩过的人,才对败北女角扔石头",
            "volume": "第二卷",
        },
        {
            "id": "mk-24",
            "question": "八奈见在浴室聊到草介后，为什么默默按住小腹说要努力减重？",
            "question_type": "emotion",
            "gold_answer": "因为草介喜欢大胸部的女生，她觉得自己是输在了其他部分，聊得越聊越伤心，于是悄悄捏起腹部的赘肉说要减重。",
            "gold_chunk_id": "chunk_b38423617bdf832cb250eaa0",
            "gold_evidence": "这话题愈聊愈伤心,还是先停吧?...八奈见默默地按住小腹。......要努力减重才行。一面说著,她悄悄用指头捏起腹部的赘肉",
            "chapter": "第一卷 特典 Intermission 少女会议的B to E",
            "volume": "第一卷",
        },
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只校验不写盘")
    args = parser.parse_args()

    added = 0
    for corpus, questions in NEW_QUESTIONS.items():
        path = QUESTIONS_DIR / f"{corpus}.json"
        if not path.exists():
            print(f"[skip] {path.name} 不存在")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        existing = {q["id"] for q in data["questions"]}
        fresh = [q for q in questions if q["id"] not in existing]
        if fresh:
            data["questions"].extend(fresh)
            added += len(fresh)
            if not args.check:
                path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        print(f"{'[dry] ' if args.check else ''}{path.name}: +{len(fresh)} 题（原有 {len(existing)}）")

    print(f"\n合计新增 {added} 题")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
