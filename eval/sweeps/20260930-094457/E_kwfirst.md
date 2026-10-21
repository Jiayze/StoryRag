# 检索侧扫描：E_kwfirst

## 哈利波特

| 配置 | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50(s) | 命中数 | 重排异常 |
|---|---|---|---|---|---|---|---|---|
| exact_keyword_first=True | 40.0 | 72.0 | 84.0 | 0.5301 | 0.6036 | 1.04 | 21/25 | — |
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 52.0 | 84.0 | 88.0 | 0.6717 | 0.7240 | 1.21 | 22/25 | — |
| exact_keyword_first=False | 44.0 | 80.0 | 88.0 | 0.5688 | 0.6430 | 0.88 | 22/25 | — |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 64.0 | 92.0 | 100.0 | 0.7678 | 0.8245 | 1.12 | 25/25 | — |

### 逐题配对（相对第一行配置）

| 相对 exact_keyword_first=True | 更好 | 持平 | 更差 | 净胜 |
|---|---|---|---|---|
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 9 | 16 | 0 | **+9** |
| exact_keyword_first=False | 3 | 18 | 4 | **-1** |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 13 | 11 | 1 | **+12** |

### 分题型（R@1 / R@10）

| 题型 | n | exact_keyword_first=True | exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | exact_keyword_first=False | exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 |
|---|---|---|---|---|---|
| causal | 5 | 40% / 100% | 40% / 100% | 40% / 80% | 60% / 100% |
| detail | 9 | 11% / 78% | 44% / 89% | 22% / 89% | 56% / 100% |
| emotion | 2 | 50% / 100% | 50% / 100% | 50% / 100% | 50% / 100% |
| event | 3 | 67% / 67% | 67% / 67% | 67% / 67% | 67% / 100% |
| location | 3 | 67% / 100% | 67% / 100% | 67% / 100% | 100% / 100% |
| person_list | 2 | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| relation | 1 | 0% / 0% | 0% / 0% | 0% / 100% | 0% / 100% |

## 魔戒

| 配置 | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50(s) | 命中数 | 重排异常 |
|---|---|---|---|---|---|---|---|---|
| exact_keyword_first=True | 37.5 | 54.2 | 66.7 | 0.4312 | 0.4853 | 1.01 | 16/24 | — |
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 50.0 | 75.0 | 83.3 | 0.6024 | 0.6581 | 1.11 | 20/24 | — |
| exact_keyword_first=False | 41.7 | 58.3 | 66.7 | 0.4813 | 0.5249 | 0.81 | 16/24 | — |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 70.8 | 87.5 | 87.5 | 0.7812 | 0.8051 | 0.85 | 21/24 | — |

### 逐题配对（相对第一行配置）

| 相对 exact_keyword_first=True | 更好 | 持平 | 更差 | 净胜 |
|---|---|---|---|---|
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 8 | 14 | 2 | **+6** |
| exact_keyword_first=False | 5 | 17 | 2 | **+3** |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 12 | 10 | 2 | **+10** |

### 分题型（R@1 / R@10）

| 题型 | n | exact_keyword_first=True | exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | exact_keyword_first=False | exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 |
|---|---|---|---|---|---|
| causal | 3 | 0% / 67% | 33% / 100% | 67% / 67% | 100% / 100% |
| detail | 8 | 62% / 62% | 50% / 75% | 50% / 62% | 50% / 75% |
| emotion | 1 | 100% / 100% | 100% / 100% | 0% / 100% | 100% / 100% |
| event | 4 | 0% / 50% | 25% / 75% | 25% / 50% | 50% / 75% |
| location | 4 | 50% / 75% | 50% / 75% | 50% / 75% | 75% / 100% |
| person_list | 2 | 0% / 50% | 50% / 100% | 0% / 50% | 100% / 100% |
| relation | 2 | 50% / 100% | 100% / 100% | 50% / 100% | 100% / 100% |

## 败犬女主太多啦!

| 配置 | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50(s) | 命中数 | 重排异常 |
|---|---|---|---|---|---|---|---|---|
| exact_keyword_first=True | 16.7 | 25.0 | 33.3 | 0.2085 | 0.2373 | 2.21 | 8/24 | — |
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 25.0 | 37.5 | 45.8 | 0.3150 | 0.3493 | 3.02 | 11/24 | — |
| exact_keyword_first=False | 20.8 | 33.3 | 58.3 | 0.2827 | 0.3515 | 1.53 | 14/24 | — |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 50.0 | 79.2 | 79.2 | 0.6090 | 0.6546 | 1.70 | 19/24 | — |

### 逐题配对（相对第一行配置）

| 相对 exact_keyword_first=True | 更好 | 持平 | 更差 | 净胜 |
|---|---|---|---|---|
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 4 | 20 | 0 | **+4** |
| exact_keyword_first=False | 8 | 12 | 4 | **+4** |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 15 | 7 | 2 | **+13** |

### 分题型（R@1 / R@10）

| 题型 | n | exact_keyword_first=True | exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | exact_keyword_first=False | exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 |
|---|---|---|---|---|---|
| causal | 1 | 0% / 0% | 0% / 0% | 0% / 100% | 100% / 100% |
| detail | 16 | 19% / 44% | 19% / 50% | 25% / 62% | 50% / 81% |
| emotion | 2 | 0% / 0% | 50% / 50% | 0% / 0% | 50% / 50% |
| event | 1 | 0% / 0% | 100% / 100% | 0% / 0% | 100% / 100% |
| location | 3 | 0% / 0% | 0% / 0% | 33% / 67% | 33% / 67% |
| relation | 1 | 100% / 100% | 100% / 100% | 0% / 100% | 0% / 100% |

## 美国众神

| 配置 | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50(s) | 命中数 | 重排异常 |
|---|---|---|---|---|---|---|---|---|
| exact_keyword_first=True | 33.3 | 62.5 | 62.5 | 0.4493 | 0.4934 | 0.98 | 15/24 | — |
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 45.8 | 62.5 | 62.5 | 0.5312 | 0.5551 | 0.93 | 15/24 | — |
| exact_keyword_first=False | 37.5 | 62.5 | 75.0 | 0.4796 | 0.5429 | 0.69 | 18/24 | — |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 79.2 | 91.7 | 91.7 | 0.8542 | 0.8705 | 0.71 | 22/24 | — |

### 逐题配对（相对第一行配置）

| 相对 exact_keyword_first=True | 更好 | 持平 | 更差 | 净胜 |
|---|---|---|---|---|
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 4 | 20 | 0 | **+4** |
| exact_keyword_first=False | 5 | 15 | 4 | **+1** |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 14 | 8 | 2 | **+12** |

### 分题型（R@1 / R@10）

| 题型 | n | exact_keyword_first=True | exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | exact_keyword_first=False | exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 |
|---|---|---|---|---|---|
| causal | 1 | 0% / 0% | 0% / 0% | 0% / 0% | 100% / 100% |
| detail | 18 | 44% / 72% | 56% / 72% | 50% / 89% | 78% / 89% |
| emotion | 2 | 0% / 50% | 0% / 50% | 0% / 50% | 50% / 100% |
| event | 2 | 0% / 50% | 50% / 50% | 0% / 50% | 100% / 100% |
| location | 1 | 0% / 0% | 0% / 0% | 0% / 0% | 100% / 100% |

## 冰与火之歌

| 配置 | R@1 | R@5 | R@10 | MRR | nDCG@10 | p50(s) | 命中数 | 重排异常 |
|---|---|---|---|---|---|---|---|---|
| exact_keyword_first=True | 25.0 | 50.0 | 58.3 | 0.3546 | 0.4096 | 1.10 | 14/24 | — |
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 25.0 | 62.5 | 66.7 | 0.3858 | 0.4544 | 1.12 | 16/24 | — |
| exact_keyword_first=False | 29.2 | 66.7 | 66.7 | 0.4514 | 0.5061 | 0.90 | 16/24 | — |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 70.8 | 83.3 | 83.3 | 0.7604 | 0.7789 | 1.01 | 20/24 | — |

### 逐题配对（相对第一行配置）

| 相对 exact_keyword_first=True | 更好 | 持平 | 更差 | 净胜 |
|---|---|---|---|---|
| exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | 5 | 18 | 1 | **+4** |
| exact_keyword_first=False | 8 | 13 | 3 | **+5** |
| exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 | 13 | 10 | 1 | **+12** |

### 分题型（R@1 / R@10）

| 题型 | n | exact_keyword_first=True | exact_keyword_first=True rr=True rr_top_n=0 rrW=1.0 | exact_keyword_first=False | exact_keyword_first=False rr=True rr_top_n=0 rrW=1.0 |
|---|---|---|---|---|---|
| causal | 1 | 0% / 100% | 0% / 100% | 0% / 100% | 100% / 100% |
| detail | 13 | 31% / 69% | 31% / 77% | 38% / 69% | 77% / 92% |
| emotion | 2 | 50% / 100% | 50% / 100% | 50% / 100% | 100% / 100% |
| event | 2 | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| location | 4 | 25% / 50% | 25% / 50% | 0% / 75% | 50% / 75% |
| person_list | 1 | 0% / 0% | 0% / 0% | 100% / 100% | 100% / 100% |
| relation | 1 | 0% / 0% | 0% / 100% | 0% / 0% | 100% / 100% |
