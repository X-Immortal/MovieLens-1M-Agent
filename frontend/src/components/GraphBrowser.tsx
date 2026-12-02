import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Button, Descriptions, Input, Modal, Segmented, Select, Space, Tag, Tooltip, Typography } from 'antd';
import {
  AimOutlined,
  ArrowLeftOutlined,
  FullscreenExitOutlined,
  FullscreenOutlined,
  ZoomInOutlined,
  ZoomOutOutlined,
} from '@ant-design/icons';
import * as echarts from 'echarts/core';
import { GraphChart } from 'echarts/charts';
import { TooltipComponent } from 'echarts/components';
import { LabelLayout } from 'echarts/features';
import { CanvasRenderer } from 'echarts/renderers';
import { get } from '../api';

echarts.use([GraphChart, TooltipComponent, LabelLayout, CanvasRenderer]);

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
const limitOptions = [
  { value: 25, label: '25 节点' },
  { value: 50, label: '50 节点' },
  { value: 80, label: '80 节点' },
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
  graphId?: string;
  onClose: () => void;
};

export default function GraphBrowser({ open, initialNode, graphId, onClose }: Props) {
  const initial = splitNodeId(initialNode || 'user:1');
  const [kind, setKind] = useState<'user' | 'movie' | 'genre'>(initial.kind);
  const [value, setValue] = useState(initial.value);
  const [history, setHistory] = useState<string[]>([]);
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [layoutMode, setLayoutMode] = useState<'force' | 'columns'>('force');
  const [limit, setLimit] = useState<number>(25);
  const limitRef = useRef<number>(25);
  const graphIdRef = useRef<string | undefined>(graphId);
  graphIdRef.current = graphId;
  const [fullscreen, setFullscreen] = useState(false);
  const [resetTick, setResetTick] = useState(0);
  const [canvasEl, setCanvasEl] = useState<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.EChartsType | undefined>(undefined);

  const load = useCallback(async (target: string, pushHistory = true, customLimit?: number) => {
    const clean = target.trim();
    if (!clean) return;
    setLoading(true);
    setError('');
    try {
      const effLimit = customLimit ?? limitRef.current;
      const gid = graphIdRef.current;
      const suffix = gid ? `&graph_id=${encodeURIComponent(gid)}` : '';
      const result = await get<any>(`/api/graph/neighbors?node=${encodeURIComponent(clean)}&limit=${effLimit}${suffix}`);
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
    const target = initialNode || data?.detail?.node || `${kind}:${value}` || 'user:1';
    if (initialNode && initialNode !== data?.detail?.node) {
      setHistory([]);
      load(target, false);
    } else if (!data || (graphId && data?.graph?.graph_id !== graphId)) {
      load(target, false);
    }
  }, [open, initialNode, graphId]);

  useEffect(() => {
    if (!open || !canvasEl || !data?.nodes?.length) return;
    const chart = echarts.init(canvasEl);
    instanceRef.current = chart;
    const width = canvasEl.clientWidth || 780;
    const height = canvasEl.clientHeight || 480;
    const totals: Record<number, number> = { 0: 0, 1: 0, 2: 0 };
    for (const item of data.nodes) {
      const category = typeIndex[item.type] ?? 1;
      totals[category]++;
    }
    const buckets: Record<number, number> = { 0: 0, 1: 0, 2: 0 };
    const colX = [Math.max(80, width * 0.14), width * 0.48, Math.min(width - 130, width * 0.82)];
    const ySpan = Math.max(400, height - 64);
    const graphNodes = data.nodes.map((item: any) => {
      const category = typeIndex[item.type] ?? 1;
      const position = buckets[category]++;
      const total = totals[category] || 1;
      const y = total === 1 ? height / 2 : 32 + (position * ySpan) / (total - 1);
      const isFocus = item.id === data.detail?.node;
      const baseNode: Record<string, any> = {
        id: item.id,
        name: item.id,
        value: item.label,
        label: {
          show: true,
          formatter: item.label,
          position: 'right',
          width: layoutMode === 'columns' ? 160 : 128,
          overflow: 'truncate',
          fontSize: isFocus ? 12 : (total > 18 && layoutMode === 'columns' ? 10 : 11),
          fontWeight: isFocus ? 600 : 400,
          color: isFocus ? '#0d3142' : '#2c4252',
        },
        category,
        symbolSize: isFocus ? 28 : item.type === 'user' ? 20 : item.type === 'genre' ? 22 : 14,
        itemStyle: isFocus ? { borderColor: '#0e3c52', borderWidth: 3 } : undefined,
      };
      if (layoutMode === 'columns') {
        baseNode.x = colX[category];
        baseNode.y = y;
      }
      return baseNode;
    });
    chart.setOption({
      animation: layoutMode === 'force',
      animationDurationUpdate: 280,
      tooltip: {
        formatter: (params: any) =>
          params.dataType === 'edge'
            ? `${params.data.relation || ''} ${params.data.label || ''}`.trim()
            : `${params.data.value || params.data.id}（点击展开邻域）`,
      },
      series: [{
        type: 'graph',
        layout: layoutMode === 'force' ? 'force' : 'none',
        roam: true,
        roamTrigger: 'global',
        draggable: true,
        zoom: layoutMode === 'force' ? (height < 520 ? 0.86 : 0.94) : 1,
        scaleLimit: { min: 0.4, max: 4 },
        categories,
        label: { show: true, position: 'right' },
        labelLayout: { hideOverlap: true },
        ...(layoutMode === 'force'
          ? {
              force: {
                initLayout: 'circular',
                repulsion: data.nodes.length > 40 ? 300 : 380,
                edgeLength: [75, 135],
                gravity: 0.12,
                friction: 0.6,
              },
            }
          : {}),
        lineStyle: { color: '#b4c5d0', width: 0.9, opacity: 0.58, curveness: layoutMode === 'force' ? 0.08 : 0.04 },
        edgeSymbol: ['none', 'arrow'],
        edgeSymbolSize: [4, 7],
        edgeLabel: { show: false, fontSize: 10, color: '#536c7d' },
        emphasis: {
          focus: 'adjacency',
          lineStyle: { width: 2.2, color: '#247c9b', opacity: 0.95 },
          edgeLabel: { show: true, formatter: (params: any) => params.data?.label || params.data?.relation || '' },
        },
        data: graphNodes,
        edges: data.edges.map((edge: any) => ({
          source: edge.from,
          target: edge.to,
          relation: edge.relation,
          label: edge.label,
        })),
      }],
    });
    chart.on('click', (params: any) => {
      if (params.dataType === 'node' && params.data?.id) load(params.data.id);
    });
    const observer = new ResizeObserver(() => {
      if (canvasEl.clientWidth > 0 && canvasEl.clientHeight > 0) chart.resize();
    });
    observer.observe(canvasEl);
    return () => {
      observer.disconnect();
      chart.dispose();
      instanceRef.current = undefined;
    };
  }, [data, open, canvasEl, load, layoutMode, resetTick]);

  useEffect(() => {
    if (!open) return;
    const id = window.setTimeout(() => instanceRef.current?.resize(), 80);
    return () => window.clearTimeout(id);
  }, [fullscreen, open]);

  const adjustZoom = (factor: number) => {
    const chart = instanceRef.current;
    if (!chart) return;
    const opt = chart.getOption() as any;
    const current = Number(opt?.series?.[0]?.zoom) || 1;
    const next = Math.max(0.4, Math.min(4, Number((current * factor).toFixed(2))));
    chart.setOption({ series: [{ zoom: next }] });
  };

  const changeLimit = (nextLimit: number) => {
    setLimit(nextLimit);
    limitRef.current = nextLimit;
    const currentNode = data?.detail?.node || `${kind}:${value}`.trim();
    if (currentNode) load(currentNode, false, nextLimit);
  };

  const goBack = () => {
    if (!history.length) return;
    const prev = history[history.length - 1];
    setHistory((stack) => stack.slice(0, -1));
    load(prev, false);
  };

  const attributes = data?.detail?.attributes || {};
  return <Modal
    open={open}
    onCancel={onClose}
    footer={null}
    className={fullscreen ? 'graph-modal-full' : undefined}
    width={fullscreen ? '100vw' : 'min(1220px, 95vw)'}
    title="知识图谱浏览器"
    destroyOnClose
  >
    <div className="graph-browser">
      <div className="graph-controls">
        <div className="graph-toolbar-row">
          <Space wrap>
            {history.length > 0 && <Button icon={<ArrowLeftOutlined />} onClick={goBack} disabled={loading}>返回</Button>}
            <Space.Compact>
              <Select value={kind} onChange={(next) => setKind(next)} options={kindOptions} style={{ width: 78 }} />
              <Input value={value} onChange={(event) => setValue(event.target.value)} onPressEnter={submitSearch}
                     style={{ width: 180 }} placeholder={placeholders[kind]} />
              <Button type="primary" onClick={submitSearch} loading={loading}>定位</Button>
            </Space.Compact>
            {quickNodes.map((item) => (
              <Button key={item.id} size="small" onClick={() => load(item.id)} disabled={loading}>{item.label}</Button>
            ))}
            <Tag color="blue">图谱 {data?.graph?.graph_id || '—'}</Tag>
            <Tag>显示 {data?.nodes?.length ?? 0} / 邻域 {data?.graph?.nodes ?? 0} 节点 · {data?.edges?.length ?? 0} 关系</Tag>
          </Space>
          <Space wrap className="graph-view-tools">
            <Segmented
              size="small"
              value={layoutMode}
              onChange={(val) => setLayoutMode(val as 'force' | 'columns')}
              options={[
                { value: 'force', label: '力导向' },
                { value: 'columns', label: '三列分层' },
              ]}
            />
            <Select size="small" value={limit} onChange={changeLimit} options={limitOptions} style={{ width: 96 }} disabled={loading} />
            <Space.Compact size="small">
              <Tooltip title="缩小"><Button icon={<ZoomOutOutlined />} onClick={() => adjustZoom(0.8)} /></Tooltip>
              <Tooltip title="放大"><Button icon={<ZoomInOutlined />} onClick={() => adjustZoom(1.25)} /></Tooltip>
              <Tooltip title="重置视图"><Button icon={<AimOutlined />} onClick={() => setResetTick((n) => n + 1)} /></Tooltip>
            </Space.Compact>
            <Button
              size="small"
              icon={fullscreen ? <FullscreenExitOutlined /> : <FullscreenOutlined />}
              onClick={() => setFullscreen((prev) => !prev)}
            >
              {fullscreen ? '退出全屏' : '全屏'}
            </Button>
          </Space>
        </div>
        <div className="graph-legend">
          {categories.map((cat) => (
            <span key={cat.name} className="legend-item">
              <span className="legend-dot" style={{ background: cat.itemStyle.color }} />
              {cat.name}
            </span>
          ))}
          <span className="legend-tip">滚轮缩放 / 拖拽节点或平移画布 / 点击节点展开邻域 / 悬停连线查看评分或关系</span>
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
