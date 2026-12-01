import { useEffect, useRef, useState } from 'react';
import { Button, Modal } from 'antd';
import { FullscreenOutlined } from '@ant-design/icons';
import * as echarts from 'echarts/core';
import { ScatterChart } from 'echarts/charts';
import { GridComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { count } from '../format';

echarts.use([ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const palette = ['#247c9b', '#e1a466', '#70a77d', '#9c83b5', '#bf6f7b', '#7d93bd', '#a6a060', '#619e9c'];

type Props = { rows?: any[]; title: string; experimentId?: string };

function mountScatterChart(el: HTMLDivElement, rows: any[], enlarged: boolean) {
  const values = rows.filter((row) => Number.isFinite(Number(row.component_1)) && Number.isFinite(Number(row.component_2)));
  if (!values.length) return undefined;
  const chart = echarts.init(el);
  chart.setOption({
    animation: false,
    grid: enlarged ? { left: 56, right: 28, top: 28, bottom: 48 } : { left: 44, right: 18, top: 20, bottom: 38 },
    tooltip: { trigger: 'item', formatter: (params: any) => `用户 ${params.data.userId ?? '—'}<br/>(${params.value[0]}, ${params.value[1]})` },
    xAxis: { name: '分量 1', nameLocation: 'middle', nameGap: enlarged ? 32 : 28, type: 'value', scale: true, splitLine: { lineStyle: { color: '#e4ebef' } } },
    yAxis: { name: '分量 2', nameLocation: 'middle', nameGap: enlarged ? 40 : 34, type: 'value', scale: true, splitLine: { lineStyle: { color: '#e4ebef' } } },
    series: [{
      type: 'scatter',
      symbolSize: enlarged ? 9 : 7,
      data: values.map((row) => ({
        value: [Number(row.component_1), Number(row.component_2)],
        userId: row.UserID,
        itemStyle: { color: palette[Number(row.kmeans) % palette.length] || palette[0], opacity: 0.72 },
      })),
    }],
  });
  const observer = new ResizeObserver(() => chart.resize());
  observer.observe(el);
  return { chart, dispose: () => { observer.disconnect(); chart.dispose(); } };
}

export default function ScatterPlot({ rows = [], title, experimentId }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.EChartsType | undefined>(undefined);
  const [expanded, setExpanded] = useState(false);
  const [modalEl, setModalEl] = useState<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const mounted = mountScatterChart(ref.current, rows, false);
    if (!mounted) return;
    chartRef.current = mounted.chart;
    return () => {
      mounted.dispose();
      chartRef.current = undefined;
    };
  }, [rows]);

  useEffect(() => {
    if (!expanded || !modalEl) return;
    const mounted = mountScatterChart(modalEl, rows, true);
    return () => mounted?.dispose();
  }, [expanded, modalEl, rows]);

  const download = () => {
    const url = chartRef.current?.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: '#fff' });
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title.replace(/\s+/g, '-')}-${experimentId || 'experiment'}.png`;
    link.click();
  };

  return <div className="plot-card">
    <div className="plot-heading">
      <div><strong>{title}</strong><span>{count(rows.length)} 个用户坐标</span></div>
      <div className="plot-actions">
        <button className="link-button" onClick={download} type="button">下载 PNG</button>
        <Button size="small" icon={<FullscreenOutlined />} onClick={() => setExpanded(true)}>放大查看</Button>
      </div>
    </div>
    <div className="plot" ref={ref} role="img" aria-label={`${title} 用户前两个分量的散点图`} />
    <p className="plot-note">颜色对应原始画像空间的 K-Means 群体。</p>
    <Modal
      open={expanded}
      onCancel={() => setExpanded(false)}
      footer={null}
      className="graph-modal-full"
      width="100vw"
      title={`${title} · ${count(rows.length)} 个用户坐标`}
      destroyOnClose
    >
      <div className="scatter-modal-plot" ref={setModalEl} role="img" aria-label={`${title} 散点图全屏视图`} />
      <p className="plot-note">颜色对应原始画像空间的 K-Means 群体；鼠标悬停点位查看用户编号与坐标。</p>
    </Modal>
  </div>;
}
