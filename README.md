# StoryRAG

StoryRAG 是一个在本机运行的中文小说和长文本问答工具。导入 TXT 后，可以选书提问、查看原文、固定片段继续追问，或把选中的书导出为知识包。界面使用 React，通过本机 FastAPI 服务调用 Python 检索和问答。

**本机运行时，模型请求仍可能把文本发给外部服务。** 请先在设置页或导入预览里核对服务主机和数据流向。模型调用可能产生费用。

| 阶段 | 配置远程服务时可能发出的内容 |
| --- | --- |
| 文档预处理 | 默认使用本地规则。启用 LLM 增强后会发送章节、片段及人物线索 |
| 向量编码 | API 模式发送正文分块、合成索引或检索词。本地 late chunking 使用已缓存的模型 |
| 查询规划与重排 | 启用时分别发送问题和相关线索、问题和候选原文 |
| 回答与重试 | 问题、历史消息、别名提示、固定原文和检索证据。纠正格式或引文时可能附上上次回复 |

浏览器只与本机服务通信。网页设置允许修改回答模型、保留片段数、查询分析和邻文扩展。密钥和服务地址在本机 `.env` 中配置，修改后重启服务。日志、缓存、暂存文件和导出的 ZIP 都可能包含私有内容。

## 快速启动

使用 Python 3.11 至 3.13。在项目根目录打开 PowerShell。已有虚拟环境可以跳过第一行，已有配置会保留。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web,dev]"
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

在 `.env` 中填写兼容的对话服务密钥 `DEEPSEEK_API_KEY`。默认 API 编码还需配置 `SILICONFLOW_API_KEY`。服务地址和模型名见 [.env.example](.env.example)。避免把行尾注释写进设置值。

### 浏览器阅读

从源码首次运行或更改前端代码后，使用 Node.js 24 构建页面。只在构建时需要 Node.js。

```powershell
npm.cmd --prefix web ci --ignore-scripts
npm.cmd --prefix web run build
.\StoryRag-Web.cmd
```

此后可双击 [StoryRag-Web.cmd](StoryRag-Web.cmd)，或运行 `.\.venv\Scripts\python.exe run_web.py`。启动器绑定 `127.0.0.1` 的空闲端口，自动打开浏览器。使用 `--port 8765` 可指定端口，`--no-open` 在终端打印一次性链接。链接有效 5 分钟，请勿转发。无需启动 Vite 开发服务器。

1. 在「我的书架」选择已通过索引核对的书。未登记的 TXT 单独计数。缺块或 ID 不一致的书会提示检查。
2. 选择全书、指定分卷或「读到某章」。章节从 1 开始显示，以预处理识别的顺序为准。卷序无法核实时不开放按章限制。指定分卷只限定检索分卷，按章模式还会排除合成索引、全书别名、关系表和越界邻文。
3. 输入问题，按 Enter 发送，Shift + Enter 换行。点击引文编号核对高亮原句。「核对原文」标题栏会按可用宽度显示当前页和相邻页码，最多 5 个。点击页码直接跳转，用左右箭头逐段浏览。窄屏可在原文和问答之间切换。可固定最多 6 个片段用于下一问。
4. 刷新页面可恢复本次会话和进行中的任务，使用「新建独立会话」打开独立标签页。历史保存在服务进程内，最多 24 轮，当前会话有效 8 小时。草稿和会话凭据保存在该标签页的 sessionStorage。切换书或范围会清除当前会话的历史和固定片段。更新书库或别名会使旧证据失效。
5. 用右上角「退出本机服务」或终端 Ctrl+C 停止服务。只关闭标签页时，服务仍在运行。网页端和建库命令不能同时占用同一预处理目录或向量库。

浏览器服务同源提供页面与 API，使用一次性启动码、会话凭据、Host 和来源检查。它为单用户本机阅读设计，请勿通过反向代理公开。任务队列最多容纳 4 个运行中或等待中的任务，同一时刻执行一个。停止问答后不会保存迟到的结果，网络请求可能要等到返回或超时。

### 使用已有书库

源码默认读取项目根目录，安装已构建页面的 wheel 和 `web` 依赖后可运行 `storyrag-web`，默认读取 `%LOCALAPPDATA%\StoryRAG`。旧版用户可在启动前为当前 PowerShell 会话指定已有的数据根目录，网页和命令行都将从那里读取 `.env` 和相对数据路径：

```powershell
$env:STORYRAG_DATA_DIR = "$env:LOCALAPPDATA\StoryRAG"
.\.venv\Scripts\python.exe run_web.py
```

原便携版请改用 `portable.flag` 旁的 `data` 目录的绝对路径。指定目录须已存在。使用自定义配置时请核对 `RAG_DOC_DIR`、`RAG_PROCESSED_DIR`、`RAG_CHROMA_DB_DIR` 及集合名。以后从同一终端运行上述命令，或将变量保存到系统环境；写进 `.env` 不能改变它自身的位置。

## 导入、重建与恢复

将文件放在 `docs/书名/卷名.txt`。浏览器也可直接选择外部 TXT。导入已有书默认按文件指纹增量更新，未选中的卷会保留。预览列出新增、替换和跳过的文件。网页一次接受最多 60 份 TXT 或一份可信的 ZIP，请将含表单的请求控制在 128 MiB 以内。

```powershell
.\.venv\Scripts\python.exe build_db.py
.\.venv\Scripts\python.exe build_db.py --corpus "我的书" --dry-run
.\.venv\Scripts\python.exe build_db.py --corpus "我的书"
.\.venv\Scripts\python.exe build_db.py --corpus "我的书" --rebuild
```

- 第一条和带 `--dry-run` 的命令只列出待处理文件，不打开向量库或调用模型。第三条增量导入指定目录，第四条重新计算该书全部 TXT。显式传入 `--all` 才会处理所有目录及根目录下的单文件书，包含尚未登记的评测语料。各书分别提交。
- 强制重建发现旧卷缺失时默认停止。确认只需保留现存 TXT 后，给单本书的 `--rebuild` 加上 `--confirm-removals`，按提示核对缺卷清单。正常导入不会自动迁移旧库。新旧文件混用时按文档记录处理版本、分块大小和重叠，缺失信息标为未知。切换向量模型或编码方式前，先在独立目录重建和验证。
- TXT 和建库包导入会暂存原文，并在 `processed/.ingest-*/` 备份受影响书籍的向量、预处理产物、相关 TXT、全局清单与别名。请预留足够磁盘空间。写入异常或取消会尝试恢复。若中断后仍有 `active.json`，先关闭读写书库的程序，保持原来的路径设置，再运行下方命令。恢复使用备份中的向量，无需再次请求模型。
- ZIP 包含所选书的已登记全文、预处理结果、别名及向量，覆盖到全书所有章节。导出会核对原文指纹和向量内容。确认整书覆盖会移除旧清单中不再包含的卷。未登记的其他文件会保留，遇到同名冲突或手工改动请先核对并备份。仅导入可信来源的知识包。
- 新导出的 v2 包用 `vectors.jsonl` 保存所选记录和小端 float32 向量，避免把数据库内部文件打进 ZIP。导入时在本机重建索引，无需重新调用嵌入模型。新版可读取 v1 旧包。接收 v2 包的电脑需先升级到支持该格式的版本。

```powershell
.\.venv\Scripts\python.exe build_db.py --recover
```

若恢复失败，请保留恢复目录，核对原库、磁盘空间和权限后再试。恢复记录只用于撤回中断的操作，重要书库仍需独立备份。

### 分卷管理与大文件

先退出网页服务。超过上传限制的 TXT 放进 `docs/书名/`，按上面的命令增量导入。大 ZIP 用 `--import-zip` 导入，已有同名书时须确认整书覆盖。可用 `--list-volumes` 查看卷 ID 和文件名，再按 ID 指定完整顺序或删除选定的卷。删除包括原始 TXT 和索引，请先备份，核对提示后再确认。

```powershell
.\.venv\Scripts\python.exe build_db.py --import-zip "D:\备份\我的书.zip"
.\.venv\Scripts\python.exe build_db.py --corpus "我的书" --list-volumes
.\.venv\Scripts\python.exe build_db.py --corpus "我的书" --reorder 卷ID2 卷ID1
.\.venv\Scripts\python.exe build_db.py --corpus "我的书" --delete-volumes 卷ID2
```

## 检索与回答

- `RAG_TOP_K` 默认为 3，交互界面范围为 1 至 10。开启查询规划后，模型可能拆出最多 6 个子问题，各路**依次检索**，每路最多保留 `min(top_k, 4)` 个主片段。向量、词面、元数据和关系信号参与排序，可选重排及邻文扩展。
- 同一证据在回答请求中只需一份。先按书和稳定 ID 去重，再合并文档、章节、坐标和重叠字符均匹配的片段。每个子问题保留可用的证据编号。指代追问可参考上一条用户问题。检索不到的部分不应当作否定事实。
- `RAG_EVIDENCE_CHAR_BUDGET=0` 默认不设额外总上限。设为正整数后，固定片段和检索正文共用字符预算。先保留固定片段及各路首个主块，再按排名轮流尝试添加邻文和其他完整片段。若基本证据已超预算，停止生成并提示调整。此限制不含系统提示、历史、标题和元数据，也不等于计费 token。
- 事实回答按结论、证据编号和原句进行核验。程序按 Unicode 字符计算原句位置，方便对照原文核实人物关系、事件顺序和推论。开放分析问题允许较宽松的校验。证据不足可以保留为有效拒答，模型调用或格式失败时保留草稿，避免写入成功历史。
- 章节范围限制程序传给模型的检索材料。用户自己输入的内容、模型已有知识以及识别有误的章节仍可能造成剧透。

[固定排名的证据组装对照](eval/experiments/prompt_evidence/report.md)记录了正文规模、引文覆盖、缺失回放和适用范围。

### Late chunking 试验

可选的本地编码依赖可单独安装。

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

## 开发与测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration tests/eval_runners
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pyright --pythonpath .\.venv\Scripts\python.exe
.\.venv\Scripts\python.exe -m pyright --pythonpath .\.venv\Scripts\python.exe run_web.py web_api
npm.cmd --prefix web run format:check
npm.cmd --prefix web run build
npm.cmd --prefix web test
```

Python 测试默认用隔离目录，真实语料测试需已有相应文本并显式传入 `--real-corpus`。浏览器测试使用无头 Microsoft Edge、临时 Chroma、合成小说和离线模型替身。可设置 `STORYRAG_BROWSER` 指定已安装的 Playwright 浏览器通道，或用 `STORYRAG_TEST_PYTHON` 指定项目解释器。运行测试前先构建页面。

| 目录 | 职责 |
| --- | --- |
| `web/`、`web_api/` | React / TypeScript 阅读页、同源 API、会话和任务管理 |
| `knowledge_base/`、`storage/` | 导入、恢复、知识包、向量与文件存取 |
| `preprocessing/` | 章节切分、分块、实体关系和合成角色索引 |
| `retrieval/` | 查询规划、混合检索、重排、阅读范围和邻文扩展 |
| `qa/`、`llm/` | 问答流程、证据组装、模型客户端、引文及结论校验 |
| `core/`、`providers/` | 配置、日志和服务适配 |
| `tests/`、`web/tests/`、`eval/runners/` | 回归测试、浏览器验收和评测脚本 |

## 数据与版权

请只处理你有权使用的文本。个人书库、密钥、模型缓存和导出包都应妥善保管。提交代码前请检查暂存区，避免加入原文、向量库、包含私有内容的日志或本机配置。

## 许可证

[MIT](LICENSE)
