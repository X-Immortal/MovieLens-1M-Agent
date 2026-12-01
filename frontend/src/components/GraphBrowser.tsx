import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Descriptions, Input, Modal, Select, Space, Tag, Typography } from 'antd';
import { ArrowLeftOutlined } from '@ant-design/icons';
import * as echarts from 'echarts/core';
import { GraphChart } from 'echarts/charts';
import { TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { get } from '../api';

echarts.use([GraphChart, TooltipComponent, CanvasRenderer]);

const categories = [
  { name: '用户', itemStyle: { color: '#247c9b' } },
  { name: '电影', itemStyle: { color: '#e1a466' } },
  { name: '类型', itemStyle: { color: '#70a77d' } },
];
const typeIndex: Record<string, number> = { user: 0, movie: 1, genre: 2 };
const kindOptions = [
  { value: 'user', label: '用户' },
  { value: 'movie', label: '电影' },
  { value: 'genre', label: '类型' },
];
const placeholders: Record<string, string> = {
  user: '输入用户编号，如 1',
  movie: '输入电影编号，如 2571',
  genre: '输入类型名，如 Comedy',
};
const quickNodes = [
  { label: '用户 1', id: 'user:1' },
  { label: '黑客帝国', id: 'movie:2571' },
  { label: 'Comedy 类型', id: 'genre:Comedy' },
];

function splitNodeId(nodeId: string): { kind: 'user' | 'movie' | 'genre'; value: string } {
  const [prefix, ...rest] = nodeId.split(':');
  if ((prefix === 'user' || prefix === 'movie' || prefix === 'genre') && rest.length) {
    return { kind: prefix, value: rest.join(':') };
  }
  return { kind: 'user', value: nodeId };
}

type Props = {
  open: boolean;
  initialNode?: string;
  onClose: () => void;
};

export default function GraphBrowser({ open, initialNode, onClose }: Props) {
  const initial = splitNodeId(initialNode || 'user:1');
  const [kind, setKind] = useState<'user' | 'movie' | 'genre'>(initial.kind);
  const [value, setValue] = useState(initial.value);
  const [history, setHistory] = useState<string[]>([]);
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [canvasEl, setCanvasEl] = useState<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.EChartsType | undefined>(undefined);

  const load = useCallback(async (target: string, pushHistory = true) => {
    const clean = target.trim();
    if (!clean) return;
    setLoading(true);
    setError('');
    try {
      const result = await get<any>(`/api/graph/neighbors?node=${encodeURIComponent(clean)}&limit=60`);
      setData((prev: any) => {
        if (pushHistory && prev?.detail?.node && prev.detail.node !== result.detail?.node) {
          setHistory((stack) => [...stack.slice(-9), prev.detail.node]);
        }
        return result;
      });
      const parsed = splitNodeId(result.detail?.node || clean);
      setKind(parsed.kind);
      setValue(parsed.value);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : '图谱加载失败。');
    } finally {
      setLoading(false);
    }
  }, []);

  const submitSearch = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    const target = /^(user|movie|genre):/i.test(trimmed) ? trimmed.replace(/^(user|movie|genre):/i, (m) => m.toLowerCase()) : `${kind}:${trimmed}`;
    load(target);
  };

  useEffect(() => {
    if (!open) return;
    const target = initialNode || `${kind}:${value}` || 'user:1';
    if (initialNode && initialNode !== data?.detail?.node) {
      setHistory([]);
      load(target, false);
    } else if (!data) {
      load(target, false);
    }
  }, [open, initialNode]);

  useEffect(() => {
    if (!open || !canvasEl || !data?.nodes?.length) return;
    const chart = echarts.init(canvasEl);
    instanceRef.current = chart;
    const totals: Record<number, number> = { 0: 0, 1: 0, 2: 0 };
    for (const item of data.nodes) {
      const category = typeIndex[item.type] ?? 1;
      totals[category]++;
    }
    const buckets: Record<number, number> = { 0: 0, 1: 0, 2: 0 };
    const graphNodes = data.nodes.map((item: any) => {
      const category = typeIndex[item.type] ?? 1;
      const position = buckets[category]++;
      const total = totals[category] || 1;
      const y = total === 1 ? 240 : 28 + (position * 430) / (total - 1);
      const isFocus = item.id === data.detail?.node;
      return {
        id: item.id,
        name: item.id,
        label: { show: true, formatter: item.label, fontSize: total > 18 ? 9 : 10, color: isFocus ? '#112233' : '#334' },
        category,
        x: [80, 390, 700][category],
        y,
        symbolSize: isFocus ? 22 : item.type === 'user' ? 15 : item.type === 'movie' ? 11 : 17,
      };
    });
    chart.setOption({
      animation: false,
      tooltip: { formatter: (params: any) => params.dataType === 'edge' ? `${params.data.relation} ${params.data.label || ''}` : params.data.id },
      series: [{
        type: 'graph', layout: 'none', roam: true, draggable: true,
        categories,
        label: { show: true, position: 'right' },
        lineStyle: { color: '#b9c8d0', width: 0.7, opacity: 0.6 },
        emphasis: { focus: 'adjacency', lineStyle: { width: 2 } },
        data: graphNodes,
        edges: data.edges.map((edge: any) => ({ source: edge.from, target: edge.to, relation: edge.relation, label: edge.label })),
      }],
    });
    chart.on('click', (params: any) => {
      if (params.dataType === 'node' && params.data?.id) load(params.data.id);
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(canvasEl);
    return () => {
      observer.disconnect();
      chart.dispose();
      instanceRef.current = undefined;
    };
  }, [data, open, canvasEl, load]);

  const goBack = () => {
    if (!history.length) return;
    const prev = history[history.length - 1];
    setHistory((stack) => stack.slice(0, -1));
    load(prev, false);
  };

  const attributes = data?.detail?.attributes || {};
  return <Modal open={open} onCancel={onClose} footer={null} width="min(1180px, 94vw)" title="知识图谱浏览器" destroyOnClose>
    <div className="graph-browser">
      <div className="graph-controls">
        <Space wrap>
          {history.length > 0 && <Button icon={<ArrowLeftOutlined />} onClick={goBack} disabled={loading}>返回</Button>}
          <Space.Compact>
            <Select value={kind} onChange={(next) => setKind(next)} options={kindOptions} style={{ width: 78 }} />
            <Input value={value} onChange={(event) => setValue(event.target.value)} onPressEnter={submitSearch}
                   style={{ width: 190 }} placeholder={placeholders[kind]} />
            <Button type="primary" onClick={submitSearch} loading={loading}>定位</Button>
          </Space.Compact>
          {quickNodes.map((item) => (
            <Button key={item.id} size="small" onClick={() => load(item.id)} disabled={loading}>{item.label}</Button>
          ))}
          <Tag color="blue">图谱 {data?.graph?.graph_id || '—'}</Tag>
          <Tag>节点 {data?.graph?.nodes ?? 0} / 关系 {data?.graph?.relations ?? 0}</Tag>
        </Space>
        <div className="graph-legend">
          {categories.map((cat) => (
            <span key={cat.name} className="legend-item">
              <span className="legend-dot" style={{ background: cat.itemStyle.color }} />
              {cat.name}
            </span>
          ))}
          <span className="legend-tip">滚轮缩放 / 拖拽平移 / 点击任意节点展开</span>
        </div>
      </div>
      {error && <Alert type="error" showIcon message={error} style={{ marginBottom: 8 }} />}
      <div className="graph-canvas-row">
        <div className="graph-canvas" ref={setCanvasEl} role="img" aria-label="知识图谱子图" />
        <div className="graph-detail">
          <Typography.Title level={5}>{data?.detail?.kind_label || '实体详情'}</Typography.Title>
          <Descriptions size="small" column={1} items={Object.entries(attributes).map(([key, val]) => ({ key, label: key, children: String(val) }))} />
          <Descriptions size="small" column={1} items={[
            { key: 'source', label: '数据来源', children: data?.detail?.source },
            { key: 'cutoff', label: '训练截止', children: data?.detail?.train_cutoff },
            { key: 'graph', label: '图谱版本', children: data?.detail?.graph_id },
          ]} />
        </div>
      </div>
    </div>
  </Modal>;
}
