# 简序 v3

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

普通语义检索只按相关度断层确定数量。没有断层时保留全部合格候选；全零或断层前不足三条时沿用弱候选保底。原句、改写及核验结果按版本合并为候选。管理模型分批判定与本轮任一问题相关、待定或无关，保留相关与待定项。程序保护结构化命中、已核准的原文和冲突依据。单批校验失败会保留该批，服务不可用时保留未核验候选。在「模型与检索设置 → 送入回答的证据」切换分批筛选、跨批复核或完整候选。服务配置为 `MEMORY_EVIDENCE_FILTER=llm|joint|source|all`，默认 `llm`。跨批复核仅重判待定项；无法一并核验或响应无效时沿用第一轮清单。模型调用次数、耗时及两阶段的清单可以在逐轮日志查看。逐轮日志的 `candidate_ids`、`evidence_filter`、`selected_ids` 和 `evidence_ids` 分别记录原始候选、分批结果、入选顺序和实际送入回答的版本。若完整请求超出显式设置的 `ANSWER_CONTEXT_TOKENS` 或服务商窗口，会报告超限。模型的输出预留由 `ANSWER_OUTPUT_RESERVE` 配置。

在 dev 的「送入回答的证据」中可选择「按原文核验证据（实验）」。Qwen 在原有候选上增加按摘要和完整事实召回的版本，管理模型随后按问题核验已入选版本及同范围的相邻来源。引文必须匹配对应版本可读的原文片段，送入回答的证据带有已核对的引文及来源编号。结构化结果和已核准的原文仍受保护；核验失败按批保留并在日志中标明。默认对照路径不变。

来源窗口的设计参考了 [LlamaIndex 的句子窗口实现](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/node_parser/text/sentence_window.py)。本项目按可读记忆版本、同会话消息与引文范围查找邻居，保留独立的来源编号和时间角色。跨条目指代、观察性图注与需进一步确认的线索只用于寻找证据。

逐题验收可运行 `python -m v3.tools.evaluate_semantic --reference ref.json --run wire.json --output score.json`。有独立相关性判断时可加 `--judgments blind.json`。语义题的平均标注召回、逐题查准和平均入模条数各自计分；有来源支持且实体、字段和限定值确定的标量查询单列，精确匹配失败也留在该组。

**开发验证。** `python -m unittest discover -s v3/tests -t .` 运行离线回归。`python -m v3.tools.verify_live` 调用真实模型并消耗 API 额度；`python -m v3.tools.benchmark` 运行 BGE 基准。两者均使用临时业务数据并把报告写入默认的 `v3/runtime/reports/`。
