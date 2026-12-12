# MovieLens 1M 数据分析 Agent

系统使用 Hadoop Streaming 清洗数据并评估五维质量，在统一时间切分上训练分类、聚类和降维模型；迭代三在此基础上构建电影知识图谱，提供推荐、图挖掘和链接分析工具。DeepSeek 通过 Tool Calling 选择工具、生成参数；Python 校验并执行工具，再将结果返回模型解释。网页支持连续追问、会话管理、算法对照、图谱浏览和报告下载。

## 准备与启动

需要 Docker Engine、Docker Compose 和 Bash；数据初始化脚本需要 Python 3.11 或更新版本，只使用标准库。以下命令均在项目根目录执行；Windows 可使用 WSL。命令中的 `/app` 是容器内的代码目录。

1. 执行初始化脚本，从[课程数据链接](https://box.nju.edu.cn/d/5366547b75e549ac814b/files/?p=%2Fml-1m.zip&dl=1)获取本项目使用的 `ml-1m-local-raw-v1` 数据版本：

```bash
python3 scripts/init_data.py
```

脚本校验压缩包与文件的 SHA-256，将三份数据文件及许可说明 `README` 放入 `ml-1m/`。重复运行时校验已有数据；已有文件不完整或属于其他版本时停止，并保留原文件。可用 `--data-dir <目录>` 指定其他空目录。

2. 参照 `.env.example` 在项目根目录创建 `.env`，设置 `DEEPSEEK_API_KEY`。按需配置 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL`。
3. 执行启动脚本：

```bash
./run.sh
```

`run.sh` 自动校验或下载课程数据，并在 `.env` 不存在时从 `.env.example` 创建配置文件。

打开 <http://localhost:8501>。首次运行时，在页面输入“执行默认规则清洗 MovieLens 1M 并评估五维质量”；完成后打开“分析资料”，选择清洗数据并点击“开始训练”。首次生成的清洗数据和实验会自动选中，已有版本可直接查询。

修改 API 配置后执行 `docker compose up -d --force-recreate`。使用 `docker compose down` 停止服务。源码和原始数据只读挂载，生成结果保存在 `runtime/`。API 未配置或不可用时，自然语言请求返回错误，已保存的对话与报告仍可查看。

前端使用 React + TypeScript、Vite、Ant Design、ECharts 和 Axios。需要单独调试页面时，在项目根目录启动后端，再执行：

```bash
cd frontend
npm install
npm run dev
```

Vite 开发服务器会把 `/api` 和 `/health` 请求转发到 `localhost:8501`。正式页面由 Docker 构建阶段执行 `npm run build`，镜像启动时通过 `WEB_DIR=/frontend-dist` 提供构建产物。

## 使用方式

| 任务 | 示例问题 | 主要结果 |
| --- | --- | --- |
| 分类 | 用户 1 会给电影 1 打高分吗？ | 逻辑回归与决策树的概率、类别、阈值及评价指标 |
| 聚类 | 比较用户 1、2、3 在两种聚类算法中的归属。 | K-Means 与层次聚类的群体、画像和偏好摘要 |
| 降维 | 比较 PCA 与 SVD 的二维降维结果。 | 坐标图、方差比例、重构误差、聚类对照与资源开销 |
| 数据质量 | 清洗前后的数据质量有什么变化？ | 五维评分、数据处置计数、异常原因与数据样例 |
| 推荐 | 为 UserID 1 推荐 10 部电影，排除恐怖片 | UUCF 与 IICF 的排序、分数、邻居/相似电影证据和图谱版本 |
| 图挖掘 | 发现电影社区，分成 8 个，比较两种算法 | K-Means 与 Ward 层次聚类的社区、模块度、轮廓系数和代表子图 |
| 链接分析 | 列出前 10 部最重要的电影 | PageRank 与随机游走的排序、收敛、耗时和分数含义 |
| 知识图谱 | 查看知识图谱状态 / 浏览用户 1 的图谱 | 图谱版本、实体与关系、覆盖率、校验与三列子图 |

在同一会话中可以继续问“同一个用户和电影，换成决策树”“为什么这两个概率不同”。展开“分析依据”查看参数、版本、时间切分和工具调用；“分析资料”提供报告及数据文件下载，散点图下方可下载 PNG。

“分析资料”提供三个独立选择项：

- **清洗数据**：用于质量查询、清洗文件下载和下一次训练，按完成时间与评分条数显示；新执行的清洗作业对每行输入采用“先 `utf-8`、失败回退 `latin-1`”解码并输出 UTF-8。
- **分析实验**：用于预测、分群和降维，按训练时间、维数和群数显示，并注明训练来源。
- **知识图谱**：用于推荐、图挖掘、链接分析与图谱浏览，支持指定 `high_rating`、`min_support`、`top_k` 构图参数生成多个版本并在下拉框中切换或下载产物。

重新清洗、训练或构图都会新增不可变版本：新增清洗或实验会保留已有选择，构图完成时仅在尚未选中图谱的情况下自动选中，在“分析资料”内发起调优构图后页面会切换到新生成的图谱版本。每个实验与图谱均绑定其构建时的数据与实验来源，切换其他清洗或实验版本不会破坏历史产物自身记录。任务与提问在提交时固定当前选择，运行中切换不影响已提交任务；完整编号和时间切分位于“版本详情与时间切分”。

会话列表右侧的删除按钮用于删除对应对话。正在分析的会话需等待完成；新建空白对话在发送第一条消息后保存。

## Agent 工具接口

调用流程为：用户问题和会话消息 → DeepSeek 生成工具调用 → Python 校验参数并执行 → 工具结果返回 DeepSeek → 生成回答。模型可以组合调用，也可以基于已有结果回答解释性追问。接口遵循 [DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)。

| 工具 | 参数与用途 |
| --- | --- |
| `logistic_regression`、`decision_tree` | `mode=predict` 时需要 `user_id`、`movie_id`；`mode=metrics` 读取验证和测试指标 |
| `kmeans`、`agglomerative` | 查询全部群体、单个 `user_id` 或 `user_ids` 集合；可指定已保存的 `n_clusters` |
| `pca`、`truncated_svd` | 查询 `components`、`user_ids`，核对 `retention_threshold`，通过 `comparison_tools` 和 `n_clusters` 选择聚类对照 |
| `quality_report` | 读取清洗报告与样例 |
| `experiment_history` | 读取实验版本与指标摘要 |
| `hadoop_streaming` | 按 `rule_version=default-v1` 执行清洗与评分 |
| `graph_status` | 图谱版本、构图参数、实体/关系数量、覆盖率、校验与当前选择一致性 |
| `recommend_uu`、`recommend_ii` | `user_id`、`limit`、`exclude_genres`、`k_neighbors`（UUCF）、`top_k_similar`（IICF）、`min_common`；返回推荐、分数与图谱证据路径 |
| `mine_kmeans`、`mine_hierarchical`、`mine_louvain` | `clusters`、`limit`、`focus_movie_id`；返回社区、模块度、轮廓系数与子图 |
| `link_pagerank`、`link_random_walk`、`link_tspr` | `limit`、`damping`，可选 `seed_movie_id` 或 `topic`；返回排序、收敛与耗时 |
| `pca_genre_evaluate`、`kmeans_genre_evaluate` | `genre`；复用截至 T1 的 18 维高分占比画像与全局 64/16/20 划分，执行单类 PCA 降维验收或 K-Means 聚类核查并保存完整产物 |
| `execute_ptc`（PTC 模式） | `code`；在 Node.js 22 中执行 TypeScript 程序，通过本地桥接调用全部已注册业务工具并仅将精简摘要返回模型 |

完整参数 Schema 见 [ml_tools.py](app/ml_tools.py)。用户未指定算法时，每类任务对照两种算法。查询使用已登记模型；未保存的维数或群数返回明确状态。保留阈值用于检查已有方差比例，用户集合用于查询已有归属与坐标。清洗工具只响应明确的执行请求。

每次请求最多执行 6 轮工具调用，随后生成总结；模型上下文保留最近 12 轮对话。网页接收绘图坐标样本，模型消息保留前 10 行及指定用户坐标。

## 数据与评价口径

初始化脚本获取的 `ml-1m-local-raw-v1` 包含用户记录 6,946 条、电影记录 4,465 条和评分记录 1,150,241 条，与随文实验输入一致。该版本基于 [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)，保留官方版全部记录，并分别增加 906、582 和 150,032 条记录，三张表均增加约 15%。

T1 是训练期截止时间，T2 是验证期截止时间。训练评分的时间戳不晚于 T1，验证评分位于 T1 之后至 T2，测试评分位于 T2 之后。

分类标签为 `Rating >= 4`。训练事件的历史统计只使用严格更早的评分，同秒事件相互排除；验证、测试和交互预测使用 T1 快照。验证集用于选择参数与阈值，测试集用于最终评价。训练期出现过的用户与电影组合在交互预测时会从聚合特征中扣除，其预测结果属于情景估计。

聚类和降维使用训练期用户画像。类型偏差经平滑处理，未观察到的类型使用中性偏差。降维前后对照使用相同用户、群数和聚类算法；轮廓系数在各自空间计算，方差保留和重构误差单独报告。

实验设置、数据规模、评价结果和适用范围见[实验报告](docs/iteration2/迭代二实验报告.md)。

## 训练与运行产物

训练使用当前所选清洗数据，生成独立实验；也可用 `--clean-task <任务编号>` 明确指定历史清洗版本。默认生成二维表示，也可以指定维数或群数：

```bash
docker compose run --rm --no-deps movielens-agent python3 /app/ml_experiment.py train
docker compose run --rm --no-deps movielens-agent python3 /app/ml_experiment.py train --components 3
docker compose run --rm --no-deps movielens-agent python3 /app/ml_experiment.py train --clusters 5
```

| 项目相对路径 | 内容 |
| --- | --- |
| `runtime/datasets/<task_id>/` | 三张清洗数据表、`report.json` 与 `rejected/` 异常记录 |
| `runtime/experiments/<experiment_id>/` | `models/` 模型、`tables/` 分析表与快照、`report.json` |
| `runtime/jobs/<task_id>/` | 任务状态、`logs/` 日志、`work/` Hadoop 中间文件 |
| `runtime/graphs/<graph_id>/` | 不可变图谱版本目录：实体、评分、类型、相似边与 `report.json` |
| `runtime/sessions/` | 会话消息与工具调用记录 |
| `runtime/state/selection.json` | 当前选择的清洗版本、分析实验与知识图谱版本 |
| `runtime/archive/` | 迁移前的索引、报告副本及历史回归记录 |

这些目录由运行过程创建。服务启动时自动迁移旧目录，保留数据、模型和会话。清洗数据、实验与图谱均按不可变版本保存；任务中间文件不参与后续模型或图谱查询。随文的[迭代二实验结果](docs/results/iteration2.json)和[迭代三实验结果](docs/results/iteration3.json)保存报告所用统计和参数，供阅读与核对。

## 模块职责

| 模块 | 职责 |
| --- | --- |
| `app/versions.py` | 版本登记、选择持久化、训练来源校验和产物定位 |
| `app/pipeline.py`、`app/hadoop_jobs/` | Hadoop 清洗和质量评估 |
| `app/ml_experiment.py` | 特征构造、六种算法训练与评价 |
| `app/ml_tools.py`、`app/agent.py`、`app/ptc.py` | 工具参数校验、标准/PTC 双模式 LLM 调用循环、TypeScript 沙箱桥接与 Token 统计 |
| `app/genre_eval.py` | 截至 T1 的 18 维高分占比画像、全局 64/16/20 划分、单类 PCA 降维验收与 K-Means 聚类核查 |
| `app/kg.py` | 知识图谱构建、校验、来源记录与版本登记 |
| `app/kg_tools.py` | 推荐、图挖掘、链接分析与图谱邻居查询 |
| `app/workspace.py` | 版本摘要和固定版本的下载资源 |
| `app/web_server.py` | HTTP、会话和后台任务调度 |
| `frontend/src/App.tsx` | 页面布局、会话流程和消息提交 |
| `frontend/src/components/MessageView.tsx` | Agent 回答、算法结果和分析依据展示 |
| `frontend/src/components/WorkspacePanel.tsx` | 三类版本切换、实验训练、图谱构图调参与报告下载 |
| `frontend/src/components/ScatterPlot.tsx` | ECharts 降维散点图与 PNG 下载 |
| `frontend/src/components/GraphResults.tsx` | 推荐证据、社区与子图、链接排序、共同数据基础 |
| `frontend/src/components/GraphBrowser.tsx` | 用户—电影—类型三列图谱浏览与实体详情 |
| `frontend/src/api.ts` | Axios API 请求封装 |
| `app/migrate_runtime.py` | 旧运行目录迁移 |

## 验证与文档

协议和会话检查不调用外部模型；算法检查需要完成清洗与训练：

```bash
docker compose exec -T movielens-agent python3 -m unittest -v test_agent test_iteration2 test_iteration3 test_iteration4 test_sessions test_versions
curl -fsS http://localhost:8501/health
```

联网检查需要有效的 API 配置，会产生 API 用量：

```bash
docker compose exec -T -e RUN_LIVE_AGENT_TESTS=1 movielens-agent python3 -m unittest -v test_agent_live
```

相关文档：

- [迭代四实验报告](docs/iteration4/迭代四实验报告.md)与[PDF 交付报告](docs/iteration4/38.pdf)（标准模式与 PTC 对照实验及结果见 [iteration4.json](docs/results/iteration4.json)）
- [迭代三实验报告](docs/iteration3/迭代三实验报告.md)（知识图谱、推荐、图挖掘与链接分析设计与结果）
- [迭代二实验报告](docs/iteration2/迭代二实验报告.md)与[迭代二检查与演示](docs/iteration2/迭代二快捷检查与演示.md)
- [课程需求文档](docs/requirements/)

