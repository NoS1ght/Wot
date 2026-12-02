# Wot

Windows 本机桌面版在 v3 目录执行 `./tools/build_desktop.ps1 -DesktopShortcut` 构建。双击桌面上的 **Wot**，或者打开 `runtime/desktop/Wot.exe`。窗口通过 Microsoft Edge 的应用模式运行，使用本机 Python 环境和原项目目录。更换 Python 路径后可用 `-Python` 指向新的解释器重新构建。

桌面入口优先连接本项目在 127.0.0.1:8514 的服务，端口空闲时启动服务。关闭窗口后服务继续处理已提交的请求和提醒。首次由桌面启动时，证据筛选沿用试用版的 fast 设置；根目录 .env 或环境变量中指定的设置优先。服务启动日志在 `runtime/logs/desktop-service.log`。

在项目根目录 `知识表示` 下执行下面的命令，沿用根目录 `.env` 中的模型配置。前端和后端共享一个应用进程，提醒由后端启动独立进程投递。

```powershell
& 'D:\develop\ana\envs\mamba0\python.exe' -m streamlit run v3/src/frontend/app.py --server.port 8514 --server.address 127.0.0.1
```

| 目录 | 内容 |
| --- | --- |
| `src/frontend/` | 聊天气泡、来源弹窗、设置与排查页面，调用后端 `SecretaryService` |
| `src/backend/` | 对话编排、记忆读写、检索、模型、定时提醒和供页面使用的服务接口 |
| `tests/` | 使用临时库和模拟模型的回归测试 |
| `tools/` | 手动迁移、真实模型验证与检索基准 |
| `runtime/data/` | `live.sqlite3` 保存会话、记忆版本、来源、向量、提醒和气泡关联 |
| `runtime/logs/` | `turns.sqlite3` 中的 `turns` 表保存耗时等指标，`turn_context` 表保存可查看的逐轮上下文，按 `turn_id = turns.id` 关联 |
| `runtime/reports/` | 手动运行验证或基准生成的 JSON 报告 |

**看刚才一轮。** 打开「设置与详情 → 性能与上下文 → 本会话逐轮日志」，选择最上面的一轮。遗忘、过期或修正触发隐私清理后，相应调试快照会被清除。业务库和日志库通过 SQLite 附加数据库及回滚日志在同一事务中执行隐私清理。调试日志可含原文，应与业务库一起管理访问权限。

**迁移。** 初次使用已有 v2 数据时，在启动 v3 之前执行 `python -m v3.tools.migrate`。它读取 v2 的一致快照，核对、拆出日志，并保留原记忆编号。目标 `v3/runtime/` 须尚未创建；需要另一份副本时通过 `--destination` 指定新目录。应用可用环境变量 `MEMORY_V3_RUNTIME` 指向该目录。单独启动空目录会初始化新库。迁移后两个版本各自记录新对话与提醒。

写入时，来源链接、事实和日程状态通过消息编号与原文范围取回引文。首次打开旧业务库会在一个事务中迁移引用；无法还原的旧引文会使迁移回滚。摘要、事实及其限定按版本保存。核心事实先同步提交，将扩展检索词留空可触发后台补提取。等待提取时，摘要和已绑定的原文片段可在本机检索。后台仅在版本与输入指纹仍有效时发布，详情页可重试失败任务。

使用 DeepSeek 官方接口的 Flash 或 V4 Pro 生成最终回答时，默认推理强度为 low。需要调整时可设置 `ANSWER_REASONING_EFFORT`（none、low、high、max）。拆解和管理模型仍沿用其原配置。

v3 的「模型与检索设置」默认使用本地 Qwen3-Embedding-0.6B，以末词元生成单向量，按余弦相似度排序。原版 BM25 + BGE 和纯关键词检索仍可切换。两款模型按各自名称独立缓存文档向量。安装依赖使用 `python -m pip install -r v3/requirements.txt`。本机权重目录可在根目录 `.env` 设为 `V3_QWEN_PATH`，未设置时加载 Hugging Face 模型 `Qwen/Qwen3-Embedding-0.6B`。原版继续读取 `BGE_MODEL`。

普通语义检索只按相关度断层确定数量。没有断层时保留全部合格候选；全零或断层前不足三条时沿用弱候选保底。原句、改写及核验结果按版本合并为候选。管理模型分批判定与本轮任一问题相关、待定或无关，保留相关与待定项。程序保护结构化命中、已核准的原文和冲突依据。单批校验失败会保留该批，服务不可用时保留未核验候选。在「模型与检索设置 → 送入回答的证据」切换分批筛选、跨批复核或完整候选。服务配置为 `MEMORY_EVIDENCE_FILTER=llm|fast|joint|source|all`，默认 `llm`。跨批复核仅重判待定项；无法一并核验或响应无效时沿用第一轮清单。模型调用次数、耗时及两阶段的清单可以在逐轮日志查看。逐轮日志的 `candidate_ids`、`evidence_filter`、`selected_ids` 和 `evidence_ids` 分别记录原始候选、分批结果、入选顺序和实际送入回答的版本。若完整请求超出显式设置的 `ANSWER_CONTEXT_TOKENS` 或服务商窗口，会报告超限。模型的输出预留由 `ANSWER_OUTPUT_RESERVE` 配置。

聊天支持在上一条消息处理期间继续发送。每次提交用请求编号固定绑定用户消息、进度和最终回答。不同请求使用独立的 SQLite 连接和模型客户端，写入在短事务中提交，模型调用期间释放共享存储访问；同会话中较早写入的业务效果先对后续查询可见，独立读取可以重叠。同一消息中的独立查询可并行检索，按原问题顺序合并为该消息的回复。终止或重启期间未完成的请求会显示失败，界面刷新不会重新执行写入。[SQLite 连接间的事务隔离](https://www.sqlite.org/isolation.html)

在「模型与检索设置 → 送入回答的证据」选择「快速筛选（同批候选）」可试用快速模式。它沿用分批筛选的原问题、候选、保护项和校验规则；在受支持的 DeepSeek 官方接口使用关闭思考的 JSON 请求。该开关只影响证据筛选。日志的 model_calls 包含每次实际请求的阶段、HTTP 耗时与服务商用量，parallel_query_stages 可用于查看并行子查询各自的耗时。

体验版的每条请求有两条进度条。一条按输入长度和同模型历史阶段耗时估算剩余秒数；历史不足或超过以往耗时时会显示相应说明。另一条显示引擎实际进入的节点。两条都只在请求完成后显示 100%。

发消息后，初答使用回答模型和提交时本会话已可见的近期对话，与原有意图拆解、规划和记忆查询并行。初答会标明仍在核对记忆，并附一个细化问题。用初答下面的表单补充可绑定该请求，普通输入框仍会开启独立请求。终答组装前收到的补充、初答和实际记忆一同交给回答模型；初答不能充当记忆证据。终答开始后的补充创建关联的后续请求，可利用原问题、之前的补充和原终答。预览超时或失败时显示备用核查说明，原链路不等待用户回复。遗忘清理同时撤销初答、补充和相应调试上下文。

在 dev 的「送入回答的证据」中可选择「按原文核验证据（实验）」。Qwen 按摘要和完整事实补充候选，管理模型按问题核验已入选版本及同范围的相邻来源。每段引文指向对应可读版本及其原始消息。前一句可帮助解释本句中的指代，纠正或限定条件与最终选项冲突时会单独复核。格式纠错后仍不合规的批次拆小重试一次。受保护的结构化证据和已核验的来源可以进入回答；其余尚待核验的候选保存在本轮详情的「来源待核验」，相应查询标为部分覆盖。

来源窗口的设计参考了 [LlamaIndex 的句子窗口实现](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/node_parser/text/sentence_window.py)。本项目按可读记忆版本、同会话消息与引文范围查找邻居，保留独立的来源编号和时间角色。跨条目指代、观察性图注与需进一步确认的线索只用于寻找证据。

逐题验收可运行 `python -m v3.tools.evaluate_semantic --reference ref.json --run wire.json --output score.json`。有独立相关性判断时可加 `--judgments blind.json`。语义题的平均标注召回、逐题查准和平均入模条数各自计分；有来源支持且实体、字段和限定值确定的标量查询单列，精确匹配失败也留在该组。

应用默认在筛选完成后将同一批证据分成两组。管理模型先看原问题，提取主体、关系、所求对象和需要同时成立的限定，再核对入选事实或引文。回答请求中的 `answer_evidence` 可用于证明对应问题；`supporting_context` 供理解与个性化措辞。分组不会扩大或截短上游清单。消息详情可分别查看两组并跳转原文。日志中的 `evidence_ids` 保留整批原顺序，`evidence_tiers` 记录实际入模的两组物理版本 ID，`evidence_tier_review` 记录问题重点与判定。使用 `MEMORY_EVIDENCE_TIERS=off` 可回放旧的单清单格式；自行构造测试 Client 的配置字典可显式设为 `on`。

分层验收的 run 行使用同一编号空间的 `sent_ids`、`answer_evidence`、`supporting_context` 三个 ID 数组，两类互斥且并集等于实际入模编号。用合并清单计算金标召回；总体查准按独立标注的“对本轮有用”计分；第一层查准按独立标注的“能支撑所问答案或必要前提”计分。后者使用 `answer_relevant_ids` 和 `answer_irrelevant_ids`，缺少标注时报告未判定范围。有答案而核心为空不能通过，无答案题单列。当前沿用语义题宏召回至少 95%、逐题总体查准至少 40% 的硬门槛，第一层另报严格查准率。

在评测输入中，核验未完成的题设为 `execution_complete=false`，并照实填写回答入口的 `sent_ids`。报告中的 `exhaustive_gate` 需要完整可检索范围的独立相关性标注。重放已保存的本地 Qwen 重排分数可使用 `python -m v3.tools.experiments.evaluate_reranker_pool --help`。它在原候选之外保留通道内相对突出的结果及原始肯定分足够高的结果，输出供核验的候选编号。

**开发验证。** `python -m unittest discover -s v3/tests -t .` 运行离线回归。`python -m v3.tools.verify_live` 调用真实模型并消耗 API 额度；`python -m v3.tools.benchmark` 运行 BGE 基准。两者均使用临时业务数据并把报告写入默认的 `v3/runtime/reports/`。
