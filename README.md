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

使用 DeepSeek 官方接口的 Flash 或 V4 Pro 生成最终回答时，默认推理强度为 low。需要调整时可设置 `ANSWER_REASONING_EFFORT`（none、low、high、max）。拆解和管理模型仍沿用其原配置。

v3 的「模型与检索设置」默认使用本地 Qwen3-Embedding-0.6B，以末词元生成单向量，按余弦相似度排序。原版 BM25 + BGE 和纯关键词检索仍可切换。两款模型按各自名称独立缓存文档向量。安装依赖使用 `python -m pip install -r v3/requirements.txt`。本机权重目录可在根目录 `.env` 设为 `V3_QWEN_PATH`，未设置时加载 Hugging Face 模型 `Qwen/Qwen3-Embedding-0.6B`。原版继续读取 `BGE_MODEL`。

普通语义检索只按相关度断层确定数量。没有断层时保留全部合格候选；全零或断层前不足三条时沿用弱候选保底。原句、改写及核验结果按版本去重，全部以事实、摘要或本轮核准的来源片段送入回答。日志中的 `selected_ids` 可与回答请求的证据标签核对。若完整请求超出显式设置的 `ANSWER_CONTEXT_TOKENS` 或服务商窗口，会报告超限。模型的输出预留由 `ANSWER_OUTPUT_RESERVE` 配置。

**开发验证。** `python -m unittest discover -s v3/tests -t .` 运行离线回归。`python -m v3.tools.verify_live` 调用真实模型并消耗 API 额度；`python -m v3.tools.benchmark` 运行 BGE 基准。两者均使用临时业务数据并把报告写入默认的 `v3/runtime/reports/`。
