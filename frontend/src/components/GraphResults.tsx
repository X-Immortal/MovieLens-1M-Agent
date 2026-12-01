import { useEffect, useRef } from 'react';
import { Collapse, Descriptions, Table, Tag, Typography } from 'antd';
import * as echarts from 'echarts/core';
import { GraphChart } from 'echarts/charts';
import { TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { algorithmName, count, num, pct, when } from '../format';

echarts.use([GraphChart, TooltipComponent, CanvasRenderer]);

const { Text, Title } = Typography;
const palette = ['#247c9b', '#e1a466', '#70a77d', '#9c83b5', '#bf6f7b', '#7d93bd', '#a6a060', '#619e9c'];

const columns = (titles: string[]) => titles.map((title, index) => ({
  title, dataIndex: `c${index}`, key: `c${index}`, render: (value: unknown) => value ?? '—',
}));
const table = (titles: string[], rows: any[][], key: string) => (
  <Table className="compact-table" size="small" pagination={false} rowKey={(_, index) => `${key}-${index}`}
         columns={columns(titles)}
         dataSource={rows.map((row) => Object.fromEntries(row.map((value, index) => [`c${index}`, value])))} />
);

function SubgraphChart({ graph }: { graph: any }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current || !graph?.nodes?.length) return;
    const chart = echarts.init(ref.current);
    const nodeIds = new Set<string>(graph.nodes.map((node: any) => String(node.id)));
    chart.setOption({
      animation: false,
      tooltip: { formatter: (params: any) => params.dataType === 'edge' ? '' : (params.data?.title || params.data?.name || '') },
      series: [{
        type: 'graph', layout: 'force', roam: true, draggable: true,
        force: { repulsion: 70, edgeLength: 46, gravity: 0.08 },
        label: { show: false },
        lineStyle: { width: 0.6, opacity: 0.28, color: '#8ba3ad' },
        emphasis: { focus: 'adjacency', label: { show: true, fontSize: 10, formatter: (params: any) => params.data?.title || params.data?.name || '' } },
        data: graph.nodes.map((node: any) => ({
          name: String(node.id),
          title: node.title,
          symbolSize: 7,
          itemStyle: { color: palette[Math.abs(Number(node.community) || 0) % palette.length], opacity: 0.85 },
        })),
        edges: (graph.edges || [])
          .filter((edge: any) => nodeIds.has(String(edge.source)) && nodeIds.has(String(edge.target)))
          .map((edge: any) => ({ source: String(edge.source), target: String(edge.target) })),
      }],
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(ref.current);
    return () => { observer.disconnect(); chart.dispose(); };
  }, [graph]);
  return <div className="plot" ref={ref} role="img" aria-label="代表性子图" />;
}

export function GraphStatusResult({ results }: { results: any[] }) {
  const graph = results[0];
  if (!graph?.available) {
    return <><Title level={5}>知识图谱状态</Title><Text type="warning">{graph?.reason || '知识图谱不可用。'}</Text></>;
  }
  return <>
    <Title level={5}>知识图谱状态</Title>
    <Descriptions size="small" column={2} items={[
      { key: 'id', label: '图谱版本', children: graph.graph_id },
      { key: 'built', label: '构建时间', children: when(graph.built_at) },
      { key: 'nodes', label: '实体', children: count(graph.counts?.nodes) },
      { key: 'edges', label: '关系', children: count(graph.counts?.edges) },
      { key: 'users', label: '用户 / 电影 / 类型', children: `${count(graph.counts?.users)} / ${count(graph.counts?.movies)} / ${count(graph.counts?.genres)}` },
      { key: 'ratings', label: '训练期评分', children: count(graph.counts?.ratings) },
      { key: 'genre', label: '类型覆盖', children: pct(graph.coverage?.movies_with_genre) },
      { key: 'cluster', label: '画像聚类覆盖', children: pct(graph.coverage?.users_with_cluster) },
      { key: 't1', label: '训练截止 T1', children: graph.source?.T1 },
      { key: 'ok', label: '校验', children: graph.validation?.ok ? <Tag color="green">通过</Tag> : <Tag color="red">未通过</Tag> },
      { key: 'match', label: '与当前选择一致', children: graph.matches_selection ? '是' : <Tag color="orange">否，请重建</Tag> },
    ]} />
    <Collapse ghost items={[{ key: 'checks', label: `校验项（${graph.validation?.checks?.length || 0}）`, children: <ul>{graph.validation?.checks?.map((item: any) => <li key={item.name}>{item.ok ? '✓' : '✗'} {item.name}：{item.detail}</li>)}</ul> }]} />
  </>;
}

function evidenceText(evidence: any): string {
  const path = evidence.path || [];
  if (evidence.type === 'neighbor_rating' && path.length >= 3) {
    return `你与用户 ${evidence.user_id} 都评过《${evidence.shared_title || evidence.shared_movie}》（你 ${num(path[0].rating, 0)} 分、对方 ${num(path[1].rating, 0)} 分），对方给本片评 ${num(evidence.rating, 0)} 分`;
  }
  if (evidence.type === 'similar_movie' && path.length >= 2) {
    const edge = path[1];
    if (edge?.relation === 'CO_RATED') {
      return `你给《${evidence.title}》评 ${num(evidence.user_rating, 0)} 分，与本片共评 ${count(edge.co_raters)} 次（MAD 相似度 ${num(evidence.similarity, 3)}）`;
    }
    return `你给《${evidence.title}》评 ${num(evidence.user_rating, 0)} 分，图谱相似边权重 ${num(edge?.weight, 3)}（MAD 相似度 ${num(evidence.similarity, 3)}）`;
  }
  return path.map((edge: any) => `${edge.from} →${edge.relation}→ ${edge.to}`).join('；');
}

function DataBasis({ basis }: { basis: any }) {
  if (!basis) return null;
  const counts = basis.counts || {};
  const source = basis.source || {};
  return <div className="data-basis">
    <Title level={5}>共同数据基础 · {basis.graph_id}</Title>
    <Descriptions size="small" column={3} items={[
      { key: 'entity', label: '实体', children: `用户 ${count(counts.users)} · 电影 ${count(counts.movies)} · 类型 ${count(counts.genres)}` },
      { key: 'relation', label: '关系', children: `评分 ${count(counts.ratings)} · 类型 ${count(counts.movie_genre_edges)} · 相似 ${count(counts.similarity_edges)}` },
      { key: 'coverage', label: '覆盖', children: `画像用户 ${count(counts.profiled_users)} · 无训练测试用户 ${count(counts.test_users_without_training)}` },
      { key: 'movies', label: '电影覆盖', children: `有训练记录 ${count(counts.movies_with_train_ratings)} · 无 ${count(counts.movies_without_train_ratings)}` },
      { key: 'split', label: '评分切分', children: `训练 ${count(counts.train_ratings)} · 验证 ${count(counts.validation_ratings)} · 测试 ${count(counts.test_ratings)}` },
      { key: 'valid', label: '校验', children: basis.validation?.ok ? '通过' : '未通过' },
      { key: 't1', label: '训练截止 T1', children: source.T1 || '—' },
      { key: 'clean', label: '清洗版本', children: source.cleaned_data_version || source.clean_task_id || '—' },
      { key: 'exp', label: '实验版本', children: source.experiment_id || '—' },
    ]} />
  </div>;
}

export function RecommendationResult({ results }: { results: any[] }) {
  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.map((item) => {
      const evalData = item.metrics?.evaluation || {};
      const val = evalData.validation;
      const test = evalData.test;
      return <div key={`${item.tool}-${item.user_id}`} className="algorithm-block">
        <Title level={5}>{algorithmName(item.tool)} · 用户 {item.user_id}</Title>
        {table(['排名', '电影', '预测分', '可核验证据'], item.items.map((row: any) => [
          row.rank, row.title, num(row.score, 3),
          (row.evidence || []).map(evidenceText).join('；') || '图谱证据不足',
        ]), `recommend-${item.tool}`)}
        <Text type="secondary">
          图谱版本 {item.graph_id}；候选 {count(item.metrics?.candidate_movies)} 部；
          {item.tool === 'recommend_uu' ? `相似邻居 ${count(item.metrics?.neighbors)} 个，最高相似度 ${num(item.metrics?.max_similarity, 3)}` : '按目标用户看过的相似电影加权'}。
          {val?.matched ? ` 验证期 MAE ${num(val.mae, 3)} / RMSE ${num(val.rmse, 3)}（覆盖 ${pct(val.coverage)}）；` : ''}
          {test?.matched ? ` 测试期 MAE ${num(test.mae, 3)} / RMSE ${num(test.rmse, 3)}（覆盖 ${pct(test.coverage)}）。` : ''}
          {' '}注：用户性别、年龄、职业、邮编由自愿填写且未经核验。
        </Text>
      </div>;
    })}
  </>;
}

export function MiningResult({ results }: { results: any[] }) {
  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.map((item) => <div key={item.tool || item.algorithm} className="algorithm-block">
      <Title level={5}>{item.algorithm === 'louvain' ? 'Louvain 社区发现' : item.algorithm === 'hierarchical' ? 'Ward 层次聚类' : '节点相似度 K-Means'}</Title>
      <Descriptions size="small" column={3} items={[
        { key: 'k', label: '社区数', children: count(item.community_count) },
        { key: 'q', label: '模块度', children: num(item.modularity, 3) },
        { key: 's', label: '轮廓系数', children: item.silhouette === undefined ? '—' : num(item.silhouette, 3) },
        { key: 'n', label: '图节点', children: count(item.graph?.nodes) },
        { key: 'e', label: '图边', children: count(item.graph?.edges) },
        { key: 't', label: '耗时', children: `${num(item.seconds, 2)} 秒` },
      ]} />
      {table(['社区', '规模', '代表电影', '主要类型', '内部边', '割导'], (item.communities || []).map((community: any) => [
        community.community, count(community.size),
        (community.top_movies || []).slice(0, 4).map((movie: any) => movie.title).join('；'),
        (community.genres || []).join('、'), count(community.internal_edges), num(community.conductance, 3),
      ]), `mining-${item.tool || item.algorithm}`)}
      {item.focus_movie?.title && <Text type="secondary">《{item.focus_movie.title}》位于社区 {item.focus_movie.community ?? '—'}。</Text>}
      {item.subgraph?.nodes?.length ? <SubgraphChart graph={item.subgraph} /> : null}
      <Text type="secondary">仅展示前三个社区的代表性子图；节点颜色对应社区。</Text>
    </div>)}
  </>;
}

export function LinkResult({ results }: { results: any[] }) {
  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.map((item) => {
      const hasGlobal = item.items?.some((row: any) => row.global_rank !== undefined);
      const headers = hasGlobal ? ['排名', '电影', '分数', '全局排名', '主题变化', '加权度', '类型'] : ['排名', '电影', '分数', '加权度', '类型'];
      const rows = (item.items || []).map((row: any) => hasGlobal
        ? [row.rank, row.title, num(row.score, 6), row.global_rank, `${row.rank_change >= 0 ? '+' : ''}${row.rank_change}`, num(row.degree, 3), (row.genres || []).join('、')]
        : [row.rank, row.title, num(row.score, 6), num(row.degree, 3), (row.genres || []).join('、')]);
      return <div key={item.tool || item.method} className="algorithm-block">
        <Title level={5}>{item.method === 'tspr' ? `主题敏感 PageRank${item.topic ? ` · ${item.topic}` : ''}` : item.method === 'random_walk' ? `随机游走${item.seed_movie?.title ? ` · 起点《${item.seed_movie.title}》` : ''}` : 'PageRank'}</Title>
        {table(headers, rows, `link-${item.tool || item.method}`)}
        <Text type="secondary">迭代 {count(item.metrics?.iterations)} 轮，残差 {num(item.metrics?.residual, 10)}；节点 {count(item.metrics?.nodes)}、边 {count(item.metrics?.edges)}；耗时 {num(item.metrics?.seconds, 3)} 秒。分数表示网络位置，不代表电影质量或用户喜好。</Text>
      </div>;
    })}
  </>;
}
