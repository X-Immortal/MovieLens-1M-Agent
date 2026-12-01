import { useEffect, useRef, useState } from 'react';
import { Alert, Button, Descriptions, Input, Modal, Space, Tag, Typography } from 'antd';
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

export default function GraphBrowser({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [node, setNode] = useState('user:1');
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const chartRef = useRef<HTMLDivElement>(null);
  const instanceRef = useRef<echarts.EChartsType | undefined>(undefined);

  const load = async (target = node) => {
    setLoading(true); setError('');
    try {
      const result = await get<any>(`/api/graph/neighbors?node=${encodeURIComponent(target)}&limit=60`);
      setData(result);
      setNode(target);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : '图谱加载失败。');
    } finally { setLoading(false); }
  };

  useEffect(() => { if (open && !data) load(); }, [open]);

  useEffect(() => {
    if (!open || !chartRef.current || !data) return;
    const chart = echarts.init(chartRef.current);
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
    observer.observe(chartRef.current);
    return () => { observer.disconnect(); chart.dispose(); instanceRef.current = undefined; };
  }, [data, open]);

  const attributes = data?.detail?.attributes || {};
  return <Modal open={open} onCancel={onClose} footer={null} width={1180} title="知识图谱浏览器" destroyOnClose>
    <div className="graph-browser">
      <div className="graph-controls">
        <Space wrap>
          <Input value={node} onChange={(event) => setNode(event.target.value)} onPressEnter={() => load()}
                 addonBefore="节点" style={{ width: 240 }} placeholder="user:1 / movie:2571 / genre:Comedy" />
          <Button type="primary" onClick={() => load()} loading={loading}>定位节点</Button>
          <Tag color="blue">图谱版本 {data?.graph?.graph_id || '—'}</Tag>
          <Tag>节点 {data?.graph?.nodes ?? 0} / 关系 {data?.graph?.relations ?? 0}</Tag>
          <Tag>训练截止 {data?.graph?.T1 || '—'}</Tag>
        </Space>
      </div>
      {error && <Alert type="error" showIcon message={error} />}
      <div className="graph-canvas-row">
        <div className="graph-canvas" ref={chartRef} role="img" aria-label="知识图谱子图" />
        <div className="graph-detail">
          <Typography.Title level={5}>{data?.detail?.kind_label || '实体详情'}</Typography.Title>
          <Descriptions size="small" column={1} items={Object.entries(attributes).map(([key, value]) => ({ key, label: key, children: String(value) }))} />
          <Descriptions size="small" column={1} items={[
            { key: 'source', label: '来源', children: data?.detail?.source },
            { key: 'cutoff', label: '训练截止', children: data?.detail?.train_cutoff },
            { key: 'graph', label: '图谱版本', children: data?.detail?.graph_id },
          ]} />
          <Typography.Paragraph type="secondary">点击任意节点可切换中心；连线表示图谱中的评分、类型或相似关系。</Typography.Paragraph>
        </div>
      </div>
    </div>
  </Modal>;
}
