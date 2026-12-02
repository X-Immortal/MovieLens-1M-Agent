# 迭代三：知识图谱、推荐、图挖掘与链接分析 Agent

本轮在迭代一清洗数据与迭代二模型结果之上构建电影领域知识图谱，将图谱纳入多版本管理与参数调优体系，并在同一图谱版本上提供推荐、图挖掘和链接分析三类 Agent 工具。所有任务只读取训练期数据，图谱版本、数据版本、构建配置与时间边界在结果中逐项登记。实现定位、前后端修改与接口契约见 [迭代三_实现说明与变更清单.md](迭代三_实现说明与变更清单.md)。

## 1 数据边界与版本体系

| 项目 | 内容 |
| --- | --- |
| 清洗数据 | `ml-1m-clean-v1-20260930T142636Z-939659b5`（6,112 用户 / 3,941 电影 / 1,000,209 评分） |
| 迭代二实验 | `20261020T153549Z-d88b3980`（画像、K-Means/层次聚类、PCA/SVD 坐标） |
| 训练截止 T1 | 2002-08-04T23:40:58Z（epoch 1028504458） |
| 验证截止 T2 | 2002-11-16T20:45:24Z（epoch 1037479524） |
| 图谱输入 | 只使用 `Timestamp <= T1` 的 989,404 条评分；验证 5,437 条、测试 5,368 条不进入图谱或任务输入 |
| 版本存储 | 接入 `VersionStore`（`app/versions.py`）与 `runtime/state/selection.json` 的 `graph_id`，与清洗版本、实验版本并列切换 |

历史保留的 `20260930T142636Z-939659b5` 清洗数据原样保留以兼容迭代一、二演示（其中一条含西语变音符的片名在历史清洗输出中保留为 `Midaq Alley (Callejn de los milagros, El) (1995)` 的替换字符形式）。新执行的清洗流水线已在 `app/pipeline.py` 与 Hadoop 作业改为逐行 `utf-8` 严格解码、失败回退 `latin-1` 后输出 UTF-8，避免混合编码损坏。

## 2 知识图谱构建与多版本调优

图谱由 `app/kg.py` 构建，输出至 `runtime/graphs/<graph_id>/`（版本编号采用不可变的 `kg-YYYYMMDDTHHMMSSZ-<uuid8>`），并通过 `VersionStore` 登记至 `runtime/state/selection.json`。构建参数支持调优：`high_rating`（高分阈值，默认 4）、`min_support`（共同高分最小支撑数，默认 5）、`top_k`（每部电影保留最高相似邻居上限，默认 20）。

| 实体/关系 | 说明 | 来源 |
| --- | --- | --- |
| 用户 | 性别、年龄段、职业、邮编；训练期评分均值与次数、类型偏好、K-Means/层次聚类归属、PCA/SVD 坐标（派生） | `users.dat` + 迭代二 `tables/*.csv` |
| 电影 | 标题、年份、类型 | `movies.dat` |
| 类型 | 18 个电影类型 | `movies.dat` |
| 评分关系 | 用户→电影，含评分与时间戳 | `ratings.dat`（训练期） |
| 类型关系 | 电影→类型 | `movies.dat` |
| 相似关系 | 电影→电影，高分共评 Jaccard 权重与支撑数（派生） | 训练期评分 |

**校验门禁**（`report.json` 的 `validation.checks`）：实体编号唯一；评分时间不晚于 T1；评分端点均存在；电影类型覆盖 100%；相似边对称；实验来源与清洗版本一致。`validation.ok` 为 `true` 且图谱来源与当前选择一致时，推荐、图挖掘和链接分析任务才允许执行，否则拒绝运行并返回原因。

**来源记录**：`report.json` 保存 `clean_task_id`、`cleaned_data_version`、`rule_version`、`experiment_id`、`config`（构图超参）、T1/T2 与 `provenance`（原始事实与派生结果分别列出）。工作区支持多版本图谱切换与报告/CSV 产物下载，图谱浏览器展示实体详情、来源字段、训练截止与图谱版本。

## 3 电影图投影

电影—电影投影供图挖掘与链接分析使用，以默认配置（`high_rating=4`、`min_support=5`、`top_k=20`）构建的 `kg-20261202T090758Z-5a37bb16` 为基准：

- 仅纳入双方评分均不低于 `high_rating`（默认 4）的高分共评；
- 支撑数（共同高分用户数）不低于 `min_support`（默认 5）；
- 权重为 Jaccard：`w(i,j) = |U_i ∩ U_j| / |U_i ∪ U_j|`；
- 每部电影保留权重最高的 `top_k`（默认 20）个邻居，再对称化。

默认版本投影含 3,092 个节点、49,983 条无向边（双向存储 99,966 条相似边，总关系 1,095,873 条）；未达到支撑数或无训练记录的 849 部电影（239 部无训练期评分 + 610 部共评支撑不足 5 次）不进入投影，但仍保留在知识图谱实体中。

## 4 任务算法

### 4.1 推荐（两种）

| 算法 | 思路 | 可调参数与默认口径 | 证据 |
| --- | --- | --- | --- |
| UUCF | 用共同评分电影的 `1/(1+MAD)` 找相似用户，按相似度加权邻居对候选的评分 | `min_common`（默认 3）、`k_neighbors`（默认 50）、`limit`、`exclude_genres` | 共同评分电影、双方评分、邻居对候选的评分 |
| IICF | 用共同评分用户的 `1/(1+MAD)` 计算电影相似度，按相似度加权用户看过的相似电影评分 | `min_common`（默认 3）、`top_k_similar`（默认 10）、`limit`、`exclude_genres` | 相似电影、相似度、用户自己的评分 |

每条推荐返回 `path`：UUCF 为“你—共同电影—邻居—候选”，IICF 为“你—相似电影—候选”。同一组推荐超参的离线验证/测试评估结果会在当前图谱上下文中缓存复用。

### 4.2 图挖掘（两种主用 + 一种可选）

- **K-Means**：对邻接矩阵做 32 维 SVD 谱嵌入，再 K-Means 聚类，默认 8 个社区。
- **Ward 层次聚类**：同一嵌入上做凝聚式层次聚类，与 K-Means 对照。
- **Louvain**（可选）：模块度最大化，用于检验社区划分的模块度上限。

输出社区规模、代表电影（社区内加权度）、主要类型、内部边、割导、模块度、轮廓系数与代表性子图；指定 `focus_movie_id` 时，将目标电影及其所属社区一并纳入社区表与代表子图。

### 4.3 链接分析（两种主用 + 一种主题扩展）

- **PageRank**：加权无向图上的幂迭代，阻尼 0.85，残差阈值 1e-10。
- **随机游走（带重启）**：从指定电影（省略时取加权度最高者）出发，重启概率 0.15，返回关联度排序。
- **主题敏感 PageRank（TSPR）**：按类型主题调整随机跳转分布，用于“某类型最相关电影”。

结果报告迭代轮数、残差、节点/边数、耗时，并说明分数只表示网络位置，不代表电影质量。

## 5 多版本实验与对比结果

基于同一组迭代一/二历史输出构建了默认版本 `kg-20261202T090758Z-5a37bb16` 与高阈值稀疏调优版本 `kg-20261202T090806Z-37558575`，具体数值见 [iteration3.json](../results/iteration3.json)：

| 指标 | 默认版 `kg-20261202T090758Z-5a37bb16` | 调优版 `kg-20261202T090806Z-37558575` |
| --- | --- | --- |
| 构图参数 | `high_rating=4, min_support=5, top_k=20` | `high_rating=4, min_support=10, top_k=15` |
| 构建耗时与校验 | 6.588 s，校验 6/6 通过 | 5.875 s，校验 6/6 通过 |
| 图谱规模与相似边 | 10,071 实体 / 1,095,873 关系 / 99,966 相似边 | 10,071 实体 / 1,061,725 关系 / 65,818 相似边 |
| 投影规模 | 3,092 节点 / 49,983 条无向边 | 2,693 节点 / 32,909 条无向边 |
| K-Means（8 社区） | 模块度 0.3904，轮廓系数 0.3753，最大社区 78.56% | 模块度 0.3667，轮廓系数 0.3878，最大社区 80.43% |
| Ward 层次（8 社区） | 模块度 0.4171，轮廓系数 0.3303，最大社区 73.22% | 模块度 0.4328，轮廓系数 0.2634，最大社区 70.18% |
| Louvain | 模块度 0.5947（7 个社区） | 模块度 0.6204（10 个社区） |
| PageRank 收敛 | 70 轮，残差 8.21×10⁻¹¹，0.043 s | 70 轮，残差 8.81×10⁻¹¹，0.023 s |
| 随机游走（起点 Matrix） | 80 轮，残差 9.92×10⁻¹¹，0.038 s | 85 轮，残差 8.31×10⁻¹¹，0.029 s |
| TSPR（Comedy）前五首项 | Hocus Pocus (1993)（+11 位），0.046 s | Weird Science (1985)（+32 位），0.101 s |

在默认版上的代表排序与推荐表现：

- **PageRank 前五**：`Léon / Amélie (1994)`、`Raiders of the Lost Ark (1981)`、`Star Wars: Episode V - The Empire Strikes Back (1980)`、`Die Hard (1988)`、`Fargo (1996)`；调优版提高共评支撑门槛后，`Shawshank Redemption, The (1994)` 升至第 4 位、`Die Hard (1988)` 退出前五。
- **随机游走（起点 Matrix, The (1999)）前五**：`Matrix, The (1999)`、`Star Wars: Episode V`、`Star Wars: Episode IV`、`Terminator, The (1984)`、`Raiders of the Lost Ark (1981)`；调优版中第 5 位变为 `Terminator 2: Judgment Day (1991)`。
- **TSPR（Comedy）前五**：`Hocus Pocus (1993)`（全局第 12，上升 11 位）、`Ferris Bueller's Day Off (1986)`（+15 位）、`Weird Science (1985)`（+47 位）、`Groundhog Day (1993)`（+19 位）、`Mr. Mom (1983)`（+53 位）。
- **推荐示例与离线评估（用户 1）**：UUCF 首选 `Matrix, The (1999)`（9 个邻居评分），验证 MAE 0.8584 / 测试 MAE 0.8744（高分 F1 0.6477 / 0.6759）；IICF 首选保留旧版清洗字符的 `Midaq Alley` 条目，验证 MAE 0.7655 / 测试 MAE 0.7793（高分 F1 0.5631 / 0.6097）。两者基于训练期评分表与用户配置评估，在两个构图版本上指标一致。

## 6 Agent 工具与前端

| 工具 | 任务 | 输入 | 输出 |
| --- | --- | --- | --- |
| `graph_status` | graph | 无 | 版本、构图配置、实体/关系、覆盖率、校验与当前选择一致性 |
| `recommend_uu` / `recommend_ii` | recommendation | `user_id`、`limit`、`exclude_genres`、`k_neighbors`/`top_k_similar`、`min_common` | 推荐列表、分数、邻居/相似电影证据路径、参数与指标 |
| `mine_kmeans` / `mine_hierarchical` / `mine_louvain` | mining | `clusters`、`limit`、`focus_movie_id` | 社区、代表电影、模块度、轮廓系数、子图 |
| `link_pagerank` / `link_random_walk` / `link_tspr` | link | `limit`、`damping`、`seed_movie_id`/`topic` | 排序、分数、收敛、耗时、图规模 |

前端在“分析资料”提供知识图谱版本下拉切换、构图超参（`high_rating` / `min_support` / `top_k`）调整、按新版本自动选中及报告/数据文件下载，并提供“知识图谱浏览器”抽屉（用户—电影—类型三列子图、实体详情、点击节点展开、悬空边过滤）。回答内展示推荐“共同数据基础”、参数口径、证据路径、社区表与代表子图、链接排序及收敛说明。

**失败状态**：无图谱、校验未通过、图谱与当前清洗/实验选择不一致、未知用户/电影/类型、历史不足、投影为空时，工具返回明确错误，Agent 不生成替代结果。

## 7 运行与复现

```bash
# 使用默认参数构建图谱（也可在页面“分析资料”调整 high_rating / min_support / top_k 构建并切换）
docker compose exec -T movielens-agent python3 -c "from kg import build_graph; print(build_graph()['graph_id'])"

# 指定调优参数构建对比版本
docker compose exec -T movielens-agent python3 kg.py --high-rating 4 --min-support 10 --top-k 15

# 全量离线单元测试（共 70 项，其中 test_iteration3 占 25 项）
docker compose exec -T movielens-agent python3 -m unittest -v test_agent test_iteration2 test_iteration3 test_sessions test_versions
```

示例问题：“为 UserID 1 推荐 10 部电影，排除恐怖片”“发现电影社区，分成 8 个，比较两种算法”“列出前 10 部最重要的电影”“列出 Comedy 主题最相关的 5 部电影”。

## 8 局限

- 相似度只使用共同高分评分，样本少时容易并列，报告中的具体名次依赖固定的并列处理规则。
- 图投影只覆盖达到当前 `min_support` 支撑数的电影；无训练记录或支撑不足的电影在图谱中可见但不参与社区与链接分析。
- 用户性别、年龄、职业、邮编为用户自愿填写，未核验；只作为属性展示，不参与链接分析。
- 网络分数表示图谱位置，不能解释为电影质量或用户喜好；推荐分数受邻居数量和评分尺度影响。
