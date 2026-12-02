# 迭代三交付检查记录

核对日期：2026-12-02。范围为迭代三知识图谱、推荐、图挖掘与链接分析能力，以及共用的迭代一数据清洗和迭代二建模与版本体系。

需求依据：[项目总体要求](docs/引言_项目总体要求与汇报安排.md)、[迭代一要求](docs/iteration1/迭代一_Hadoop数据清洗与Agent基础.md)、[迭代二要求](docs/iteration2/迭代二_分类聚类降维与分析Agent.md)、[迭代三要求](docs/iteration3/迭代三_推荐图挖掘链接分析与知识图谱Agent.md)。实验与实现详情见[迭代二实验报告](docs/iteration2/迭代二实验报告.md)、[迭代三设计与结果](docs/iteration3/迭代三_知识图谱与任务Agent.md)、[迭代三实现说明](docs/iteration3/迭代三_实现说明与变更清单.md)，数值见[迭代二结果](docs/results/iteration2.json)与[迭代三结果](docs/results/iteration3.json)。

## 要求与实现对应

| 要求 | 实现位置 | 核对结果 |
| --- | --- | --- |
| 先构建并校验知识图谱，再运行三类任务 | [图谱构建](app/kg.py)、[图谱工具](app/kg_tools.py) | 六项校验全部通过且图谱来源与当前选择一致时才允许执行推荐、图挖掘与链接分析；缺失、校验未过或来源不一致均拒绝并返回原因 |
| 知识图谱多版本与参数调优 | [版本管理](app/versions.py)、[工作区服务](app/workspace.py)、[工作区面板](frontend/src/components/WorkspacePanel.tsx) | 图谱接入 `VersionStore` 与 `selection.json`，使用 `kg-YYYYMMDDTHHMMSSZ-<uuid8>` 隔离存放；支持 `high_rating`/`min_support`/`top_k` 构图调参、推荐 `k_neighbors`/`top_k_similar`/`min_common` 调参、下拉切换版本及产物下载 |
| 推荐（UUCF/IICF）、图挖掘（K-Means/Ward/Louvain）、链接分析（PageRank/随机游走/TSPR） | [图谱工具](app/kg_tools.py)、[工具入口](app/ml_tools.py)、[Agent](app/agent.py) | 同一 `graph_id` 投影支撑三类任务；推荐返回 `evidence[].path`；图挖掘支持 `focus_movie_id` 纳入社区表与子图；链接分析报告收敛轮数、残差、耗时与分数含义 |
| 图谱浏览器与无悬空边子图 | [图谱浏览器](frontend/src/components/GraphBrowser.tsx)、[邻居查询](app/kg_tools.py) | 按 `graph_id` 加载实体详情、来源字段与三列子图；边集按保留节点过滤，避免悬空边 |
| Hadoop 混合编码清洗修复与历史产物保留 | [清洗流水线](app/pipeline.py)、[Hadoop 作业](app/hadoop_jobs) | 新清洗任务逐行先 `utf-8` 后 `latin-1` 回退解码并输出 UTF-8；原有课程清洗产物与迭代二实验保留不变 |
| 分类、聚类、降维与前端结果展示 | [训练流程](app/ml_experiment.py)、[结果组件](frontend/src/components/GraphResults.tsx)、[对话视图](frontend/src/components/MessageView.tsx) | 保留迭代二时间切分与离线指标，支持推理思考过程实时推送与全屏图表/子图查看 |
| 失败状态与会话生命周期 | [Web 服务](app/web_server.py)、[前端应用](frontend/src/App.tsx) | 未知 ID、历史不足、无图谱或校验失败返回明确状态；运行中的会话拒绝删除 |

## 自动检查记录

离线单元测试于 2026-12-02 在 `movielens-agent` 容器内执行，5 个测试模块共 70 项全部通过（工具协议检查使用模型响应替身，图谱与模型检查使用各自临时隔离数据或已验证版本）。

| 检查 | 数量 | 覆盖内容 |
| --- | ---: | --- |
| [工具协议与会话](app/test_agent.py) | 21 | 18 个工具的参数校验、连续调用、错误回传、上下文保留与会话恢复 |
| [算法与时间特征](app/test_iteration2.py) | 8 | 分类/聚类/降维工具、时间切分、目标组合扣除、版本校验与异常状态 |
| [会话删除接口](app/test_sessions.py) | 3 | 目标会话删除、运行中保护与无效路径处理 |
| [版本选择、目录与混合编码](app/test_versions.py) | 13 | 清洗/实验/图谱版本选择、固定请求上下文、产物下载、目录迁移与 UTF-8/Latin-1 混合编码清洗测试 |
| [知识图谱与迭代三任务](app/test_iteration3.py) | 25 | 构图与推荐调优参数、校验失败与版本不一致阻断、`graph_status` 完成态、社区聚焦电影展示、无悬空边邻居查询、推荐/挖掘/链接算法 |
| [DeepSeek 联网流程](app/test_agent_live.py) | 7 组 | 覆盖迭代二追问与迭代三推荐/图挖掘/链接分析；默认跳过，需设置 `RUN_LIVE_AGENT_TESTS=1` 与真实 API 密钥执行 |
| 前端 TypeScript 与打包检查 | 1 | `tsc --noEmit` 与 Docker 镜像 `npm run build` 均退出 0 |

## 实测验证记录

2026-12-02 在保留的迭代一清洗版 `20260930T142636Z-939659b5` 与迭代二实验 `20261020T153549Z-d88b3980` 上构建了两版知识图谱并完成实时接口核对：

- **默认版图谱** `kg-20261202T090758Z-5a37bb16`（`high_rating=4, min_support=5, top_k=20`）：10,071 实体、1,095,873 关系（99,966 相似边），投影 3,092 节点 / 49,983 无向边，6 项校验全部通过，选中写入 `runtime/state/selection.json`。
- **调优对比版** `kg-20261202T090806Z-37558575`（`high_rating=4, min_support=10, top_k=15`）：10,071 实体、1,061,725 关系（65,818 相似边），投影 2,693 节点 / 32,909 无向边，6 项校验全部通过。
- **HTTP 接口验证**：`/health` 返回 `ok`；`/api/bootstrap` 返回 `versions.graph`（2 个版本）与 `graph_ready=true`；`/api/graph/neighbors` 返回 29 个节点且悬空边为 0；`/api/selection` 在两版图谱间切换与恢复成功；`/api/artifacts/graph/...` 下载报告校验一致。

## 验证范围与已知说明

- 本轮离线单测（70 项）、前端构建与 Docker 实时接口验证均已在最新代码与新生成的两版图谱上实测完成；`test_agent_live.py` 中的真实 DeepSeek API 端到端用例（7 组）需联网与 API 费用，本次仅核对语法与用例发现（未开启 `RUN_LIVE_AGENT_TESTS=1` 实跑）。
- 历史保留的 `20260930T142636Z-939659b5` 清洗数据未改动，以保持迭代一/二既有报告可复现；新运行的清洗任务才会应用混合编码逐行回退修复。
