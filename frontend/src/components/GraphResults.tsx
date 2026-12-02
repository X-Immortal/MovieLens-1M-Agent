import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { Button, Collapse, Descriptions, Modal, Table, Tabs, Tag, Typography } from 'antd';
import { FullscreenOutlined } from '@ant-design/icons';
import * as echarts from 'echarts/core';
import { GraphChart } from 'echarts/charts';
import { TooltipComponent } from 'echarts/components';
import { LabelLayout } from 'echarts/features';
import { CanvasRenderer } from 'echarts/renderers';
import { algorithmName, count, num, pct, when } from '../format';

echarts.use([GraphChart, TooltipComponent, LabelLayout, CanvasRenderer]);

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

type InspectProps = { onInspectNode?: (nodeId: string) => void };

function NodeLink({ nodeId, label, onInspectNode }: { nodeId?: string; label: string; onInspectNode?: (nodeId: string) => void }) {
  if (!nodeId || !onInspectNode) return <>{label}</>;
  return <button type="button" className="link-button node-link" onClick={() => onInspectNode(nodeId)} title="在知识图谱浏览器中查看">{label}</button>;
}

function AlgorithmTabs({ entries }: { entries: { key: string; label: string; content: ReactNode }[] }) {
  const [active, setActive] = useState(entries[0]?.key || '0');
  if (entries.length <= 1) return <>{entries[0]?.content}</>;
  return <Tabs
    className="algo-tabs"
    size="small"
    activeKey={active}
    onChange={setActive}
    items={[
      ...entries.map((entry) => ({ key: entry.key, label: entry.label, children: entry.content })),
      {
        key: '__all__',
        label: '全部展开',
        children: <div className="algo-all">{entries.map((entry) => <div key={entry.key}>{entry.content}</div>)}</div>,
      },
    ]}
  />;
}

function mountSubgraphChart(
  el: HTMLDivElement,
  graph: any,
  expanded: boolean,
  onInspectNode?: (nodeId: string) => void,
) {
  const chart = echarts.init(el);
  const nodeIds = new Set<string>(graph.nodes.map((node: any) => String(node.id)));
  const edges = (graph.edges || []).filter((edge: any) => nodeIds.has(String(edge.source)) && nodeIds.has(String(edge.target)));
  const deg = new Map<string, number>();
  for (const edge of edges) {
    const s = String(edge.source);
    const t = String(edge.target);
    deg.set(s, (deg.get(s) || 0) + 1);
    deg.set(t, (deg.get(t) || 0) + 1);
  }
  const hubIds = new Set(
    [...deg.entries()].sort((a, b) => b[1] - a[1]).slice(0, expanded ? 30 : 8).map(([id]) => id),
  );
  chart.setOption({
    animation: expanded,
    tooltip: { formatter: (params: any) => params.dataType === 'edge' ? '' : `${params.data?.title || params.data?.name || ''}（点击查看图谱）` },
    series: [{
      type: 'graph', layout: 'force', roam: true, roamTrigger: 'global', draggable: true,
      zoom: expanded ? 0.88 : 1,
      scaleLimit: { min: 0.35, max: 4 },
      force: {
        initLayout: 'circular',
        repulsion: expanded ? 210 : 120,
        edgeLength: expanded ? [60, 108] : 48,
        gravity: expanded ? 0.14 : 0.2,
      },
      label: { position: 'right', fontSize: expanded ? 11 : 10, color: '#2b4456', width: 130, overflow: 'truncate' },
      labelLayout: { hideOverlap: true },
      lineStyle: { width: 0.9, opacity: 0.36, color: '#8ba3ad' },
      emphasis: { focus: 'adjacency', label: { show: true, fontSize: 12, formatter: (params: any) => params.data?.title || params.data?.name || '' } },
      data: graph.nodes.map((node: any) => {
        const id = String(node.id);
        const d = deg.get(id) || 1;
        return {
          name: id,
          title: node.title,
          symbolSize: (expanded ? 11 : 8) + Math.min(expanded ? 10 : 8, d),
          label: { show: expanded || hubIds.has(id), formatter: node.title },
          itemStyle: { color: palette[Math.abs(Number(node.community) || 0) % palette.length], opacity: 0.9 },
        };
      }),
      edges: edges.map((edge: any) => ({ source: String(edge.source), target: String(edge.target) })),
    }],
  });
  chart.on('click', (params: any) => {
    if (params.dataType === 'node' && params.data?.name && onInspectNode) {
      onInspectNode(`movie:${params.data.name}`);
    }
  });
  const observer = new ResizeObserver(() => {
    if (el.clientWidth > 0 && el.clientHeight > 0) chart.resize();
  });
  observer.observe(el);
  return () => { observer.disconnect(); chart.dispose(); };
}

function SubgraphChart({ graph, onInspectNode }: { graph: any } & InspectProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(false);
  const [modalEl, setModalEl] = useState<HTMLDivElement | null>(null);
  const communities = [...new Set<number>((graph?.nodes || []).map((n: any) => Number(n.community)))].filter((c) => c >= 0);

  useEffect(() => {
    if (!ref.current || !graph?.nodes?.length) return;
    return mountSubgraphChart(ref.current, graph, false, onInspectNode);
  }, [graph, onInspectNode]);

  useEffect(() => {
    if (!expanded || !modalEl || !graph?.nodes?.length) return;
    return mountSubgraphChart(modalEl, graph, true, (nodeId) => {
      setExpanded(false);
      onInspectNode?.(nodeId);
    });
  }, [expanded, modalEl, graph, onInspectNode]);

  const legendItems = communities.map((cid) => (
    <span key={cid} className="legend-item">
      <span className="legend-dot" style={{ background: palette[Math.abs(cid) % palette.length] }} />
      社区 {cid}
    </span>
  ));

  return <div className="subgraph-wrap">
    <div className="subgraph-legend">
      {legendItems}
      <span className="legend-tip">前三个社区代表性子图 · 滚轮缩放 / 点击节点跳转图谱浏览器</span>
      <Button size="small" icon={<FullscreenOutlined />} onClick={() => setExpanded(true)}>放大全屏</Button>
    </div>
    <div className="subgraph-plot" ref={ref} role="img" aria-label="代表性子图" />
    <Modal
      open={expanded}
      onCancel={() => setExpanded(false)}
      footer={null}
      className="graph-modal-full"
      width="100vw"
      title="代表性社区子图"
      destroyOnClose
    >
      <div className="subgraph-legend subgraph-legend-modal">
        {legendItems}
        <span className="legend-tip">滚轮缩放 / 拖拽节点或画布 / 点击电影节点打开邻域图谱</span>
      </div>
      <div className="subgraph-modal-plot" ref={setModalEl} role="img" aria-label="代表性社区子图全屏视图" />
    </Modal>
  </div>;
}

export function GraphStatusResult({ results }: { results: any[] }) {
  const graph = results[0];
  if (!graph?.available) {
    return <><Title level={5}>知识图谱状态</Title><Text type="warning">{graph?.reason || '知识图谱不可用。'}</Text></>;
  }
  return <>
    <Title level={5}>知识图谱状态</Title>
    {graph.reason && <Text type="warning" style={{ display: 'block', marginBottom: 8 }}>{graph.reason}</Text>}
    <Descriptions size="small" column={2} items={[
      { key: 'id', label: '图谱版本', children: graph.graph_id },
      { key: 'built', label: '构建时间', children: when(graph.built_at) },
      { key: 'cfg', label: '投影参数', children: `高分 ≥ ${graph.config?.high_rating ?? 4} · 支撑 ≥ ${graph.config?.min_support ?? 5} · Top-${graph.config?.top_k ?? 20}` },
      { key: 'nodes', label: '实体', children: count(graph.counts?.nodes) },
      { key: 'edges', label: '关系', children: count(graph.counts?.edges) },
      { key: 'users', label: '用户 / 电影 / 类型', children: `${count(graph.counts?.users)} / ${count(graph.counts?.movies)} / ${count(graph.counts?.genres)}` },
      { key: 'ratings', label: '训练期评分', children: count(graph.counts?.ratings) },
      { key: 'genre', label: '类型覆盖', children: pct(graph.coverage?.movies_with_genre) },
      { key: 'cluster', label: '画像聚类覆盖', children: pct(graph.coverage?.users_with_cluster) },
      { key: 't1', label: '训练截止 T1', children: graph.source?.T1 },
      { key: 'ok', label: '校验', children: graph.validation?.ok ? <Tag color="green">通过</Tag> : <Tag color="red">未通过</Tag> },
      { key: 'match', label: '与当前选择一致', children: graph.matches_selection ? '是' : <Tag color="orange">否，请切换或重建</Tag> },
    ]} />
    <Collapse ghost items={[{ key: 'checks', label: `校验项（${graph.validation?.checks?.length || 0}）`, children: <ul>{graph.validation?.checks?.map((item: any) => <li key={item.name}>{item.ok ? '✓' : '✗'} {item.name}：{item.detail}</li>)}</ul> }]} />
  </>;
}

function EvidenceItems({ items, onInspectNode }: { items: any[]; onInspectNode?: (nodeId: string) => void }) {
  if (!items?.length) return <Text type="secondary">图谱证据不足</Text>;
  return <div className="evidence-list">
    {items.map((evidence, idx) => {
      const path = evidence.path || [];
      if (evidence.type === 'neighbor_rating' && path.length >= 3) {
        return <div className="evidence-item" key={idx}>
          <Tag color="cyan">邻居评分</Tag>
          <span>
            <NodeLink nodeId={`user:${evidence.user_id}`} label={`用户 ${evidence.user_id}`} onInspectNode={onInspectNode} />
            {' '}同评《<NodeLink nodeId={evidence.shared_movie ? `movie:${evidence.shared_movie}` : undefined} label={evidence.shared_title || String(evidence.shared_movie)} onInspectNode={onInspectNode} />》（{num(path[0].rating, 0)}/{num(path[1].rating, 0)} 分）·{' '}
            <span className="nowrap">给本片 {num(evidence.rating, 0)} 分</span>
          </span>
        </div>;
      }
      if (evidence.type === 'similar_movie' && path.length >= 2) {
        const edge = path[1];
        const isGraph = edge?.relation !== 'CO_RATED';
        return <div className="evidence-item" key={idx}>
          <Tag color={isGraph ? 'blue' : 'default'}>{isGraph ? '图谱相似边' : '共同评分'}</Tag>
          <span>
            已评《<NodeLink nodeId={evidence.movie_id ? `movie:${evidence.movie_id}` : undefined} label={evidence.title} onInspectNode={onInspectNode} />》
            <span className="nowrap">（{num(evidence.user_rating, 0)} 分）</span> ·{' '}
            {isGraph
              ? <span className="nowrap">权重 {num(edge?.weight, 3)}（MAD {num(evidence.similarity, 3)}）</span>
              : <span className="nowrap">共评 {count(edge?.co_raters)} 次（MAD {num(evidence.similarity, 3)}）</span>}
          </span>
        </div>;
      }
      return <div className="evidence-item" key={idx}>{path.map((edge: any) => `${edge.from} →${edge.relation}→ ${edge.to}`).join('；')}</div>;
    })}
  </div>;
}

function DataBasis({ basis }: { basis: any }) {
  if (!basis) return null;
  const counts = basis.counts || {};
  const source = basis.source || {};
  const label = `共同数据基础 · ${basis.graph_id}（${count(counts.nodes)} 实体 / ${count(counts.edges)} 关系 · ${basis.validation?.ok ? '校验通过' : '未通过'} · 截止 ${String(source.T1 || '').slice(0, 10) || '—'}）`;
  return <Collapse ghost className="data-basis-bar" items={[{
    key: 'basis',
    label,
    children: <Descriptions size="small" column={3} items={[
      { key: 'entity', label: '实体', children: `用户 ${count(counts.users)} · 电影 ${count(counts.movies)} · 类型 ${count(counts.genres)}` },
      { key: 'relation', label: '关系', children: `评分 ${count(counts.ratings)} · 类型 ${count(counts.movie_genre_edges)} · 相似 ${count(counts.similarity_edges)}` },
      { key: 'coverage', label: '覆盖', children: `画像用户 ${count(counts.profiled_users)} · 无训练测试用户 ${count(counts.test_users_without_training)}` },
      { key: 'movies', label: '电影覆盖', children: `有训练记录 ${count(counts.movies_with_train_ratings)} · 无 ${count(counts.movies_without_train_ratings)}` },
      { key: 'split', label: '评分切分', children: `训练 ${count(counts.train_ratings)} · 验证 ${count(counts.validation_ratings)} · 测试 ${count(counts.test_ratings)}` },
      { key: 'valid', label: '校验', children: basis.validation?.ok ? '通过' : '未通过' },
      { key: 't1', label: '训练截止 T1', children: source.T1 || '—' },
      { key: 'clean', label: '清洗版本', children: source.cleaned_data_version || source.clean_task_id || '—' },
      { key: 'exp', label: '实验版本', children: source.experiment_id || '—' },
    ]} />,
  }]} />;
}

export function RecommendationResult({ results, onInspectNode }: { results: any[] } & InspectProps) {
  const entries = results.map((item) => {
    const evalData = item.metrics?.evaluation || {};
    const val = evalData.validation;
    const test = evalData.test;
    return {
      key: `${item.tool}-${item.user_id}`,
      label: algorithmName(item.tool),
      content: <div className="algorithm-block">
        <Title level={5}>{algorithmName(item.tool)} · <NodeLink nodeId={`user:${item.user_id}`} label={`用户 ${item.user_id}`} onInspectNode={onInspectNode} /></Title>
        {table(['排名', '电影', '预测分', '可核验证据'], item.items.map((row: any) => [
          row.rank,
          <NodeLink key={row.movie_id} nodeId={`movie:${row.movie_id}`} label={row.title} onInspectNode={onInspectNode} />,
          num(row.score, 3),
          <EvidenceItems key={`ev-${row.movie_id}`} items={row.evidence} onInspectNode={onInspectNode} />,
        ]), `recommend-${item.tool}`)}
        <Text type="secondary">
          候选 {count(item.metrics?.candidate_movies)} 部；最少共评 {count(item.params?.min_common ?? 3)} 次；
          {item.tool === 'recommend_uu' ? `相似邻居 ${count(item.metrics?.neighbors)} 个（上限 ${count(item.params?.k_neighbors ?? 50)}），最高相似度 ${num(item.metrics?.max_similarity, 3)}` : `每部候选取至多 ${count(item.params?.top_k_similar ?? 10)} 部相似电影加权`}。
          {val?.matched ? ` 验证 MAE ${num(val.mae, 3)} / 测试 MAE ${num(test?.mae, 3)}。` : ''}
          {' '}注：用户性别、年龄、职业、邮编由自愿填写且未经核验。
        </Text>
      </div>,
    };
  });

  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.length > 1 && <div className="comparison-block">
      <Title level={5}>推荐算法对照</Title>
      {table(['算法', '候选电影', '验证期 MAE / RMSE', '验证覆盖', '测试期 MAE / RMSE', '高分 F1'], results.map((item) => {
        const val = item.metrics?.evaluation?.validation;
        const test = item.metrics?.evaluation?.test;
        return [
          algorithmName(item.tool),
          count(item.metrics?.candidate_movies),
          val?.matched ? `${num(val.mae, 3)} / ${num(val.rmse, 3)}` : '—',
          val?.matched ? pct(val.coverage) : '—',
          test?.matched ? `${num(test.mae, 3)} / ${num(test.rmse, 3)}` : '—',
          test?.high_rating_f1 !== undefined ? num(test.high_rating_f1, 3) : '—',
        ];
      }), 'recommend-compare')}
    </div>}
    <AlgorithmTabs entries={entries} />
  </>;
}

export function MiningResult({ results, onInspectNode }: { results: any[] } & InspectProps) {
  const algoLabel = (item: any) => item.algorithm === 'louvain' ? 'Louvain 社区发现' : item.algorithm === 'hierarchical' ? 'Ward 层次聚类' : '节点相似度 K-Means';
  const entries = results.map((item) => ({
    key: item.tool || item.algorithm,
    label: algoLabel(item),
    content: <div className="algorithm-block">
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
        <span className="inline-links" key={`c-${community.community}`}>{(community.top_movies || []).slice(0, 4).map((movie: any, idx: number) => (
          <span key={movie.movie_id}>{idx > 0 && '；'}<NodeLink nodeId={`movie:${movie.movie_id}`} label={movie.title} onInspectNode={onInspectNode} /></span>
        ))}</span>,
        (community.genres || []).join('、'), count(community.internal_edges), num(community.conductance, 3),
      ]), `mining-${item.tool || item.algorithm}`)}
      {item.focus_movie?.title && <Text type="secondary">《<NodeLink nodeId={`movie:${item.focus_movie.movie_id}`} label={item.focus_movie.title} onInspectNode={onInspectNode} />》位于社区 {item.focus_movie.community ?? '—'}。</Text>}
      {item.subgraph?.nodes?.length ? <SubgraphChart graph={item.subgraph} onInspectNode={onInspectNode} /> : null}
    </div>,
  }));

  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.length > 1 && <div className="comparison-block">
      <Title level={5}>社区发现算法对照</Title>
      {table(['算法', '社区数', '模块度', '轮廓系数', '最大社区占比', '耗时'], results.map((item) => [
        algoLabel(item),
        count(item.community_count),
        num(item.modularity, 3),
        item.silhouette === undefined ? '—' : num(item.silhouette, 3),
        pct(item.largest_share),
        `${num(item.seconds, 2)} 秒`,
      ]), 'mining-compare')}
    </div>}
    <AlgorithmTabs entries={entries} />
  </>;
}

export function LinkResult({ results, onInspectNode }: { results: any[] } & InspectProps) {
  const methodLabel = (item: any) => item.method === 'tspr'
    ? `主题敏感 PageRank${item.topic ? ` · ${item.topic}` : ''}`
    : item.method === 'random_walk'
      ? <>随机游走{item.seed_movie?.title ? <> · 起点《<NodeLink nodeId={`movie:${item.seed_movie.movie_id}`} label={item.seed_movie.title} onInspectNode={onInspectNode} />》</> : ''}</>
      : 'PageRank';
  const methodText = (item: any) => item.method === 'tspr' ? `TSPR (${item.topic || ''})` : item.method === 'random_walk' ? '随机游走' : 'PageRank';
  const entries = results.map((item) => {
    const hasGlobal = item.items?.some((row: any) => row.global_rank !== undefined);
    const headers = hasGlobal ? ['排名', '电影', '分数', '全局排名', '主题变化', '加权度', '类型'] : ['排名', '电影', '分数', '加权度', '类型'];
    const rows = (item.items || []).map((row: any) => hasGlobal
      ? [row.rank, <NodeLink key={row.movie_id} nodeId={`movie:${row.movie_id}`} label={row.title} onInspectNode={onInspectNode} />, num(row.score, 6), row.global_rank, `${row.rank_change >= 0 ? '+' : ''}${row.rank_change}`, num(row.degree, 3), (row.genres || []).join('、')]
      : [row.rank, <NodeLink key={row.movie_id} nodeId={`movie:${row.movie_id}`} label={row.title} onInspectNode={onInspectNode} />, num(row.score, 6), num(row.degree, 3), (row.genres || []).join('、')]);
    return {
      key: item.tool || item.method,
      label: methodText(item),
      content: <div className="algorithm-block">
        <Title level={5}>{methodLabel(item)}</Title>
        {table(headers, rows, `link-${item.tool || item.method}`)}
        <Text type="secondary">迭代 {count(item.metrics?.iterations)} 轮，残差 {num(item.metrics?.residual, 10)}；节点 {count(item.metrics?.nodes)}、边 {count(item.metrics?.edges)}；耗时 {num(item.metrics?.seconds, 3)} 秒。分数表示网络位置，不代表电影质量或用户喜好。</Text>
      </div>,
    };
  });

  return <>
    <DataBasis basis={results[0]?.graph_basis} />
    {results.length > 1 && <div className="comparison-block">
      <Title level={5}>链接分析算法对照</Title>
      {table(['算法', '阻尼系数', '迭代轮数', '残差', '耗时', '首名电影'], results.map((item) => [
        methodText(item),
        num(item.metrics?.damping, 2),
        count(item.metrics?.iterations),
        num(item.metrics?.residual, 10),
        `${num(item.metrics?.seconds, 3)} 秒`,
        item.items?.[0]?.title || '—',
      ]), 'link-compare')}
    </div>}
    <AlgorithmTabs entries={entries} />
  </>;
}
