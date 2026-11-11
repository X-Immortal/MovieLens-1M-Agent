import { useEffect, useRef } from 'react';
import * as echarts from 'echarts/core';
import { ScatterChart } from 'echarts/charts';
import { GridComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import { count } from '../format';

echarts.use([ScatterChart, GridComponent, TooltipComponent, CanvasRenderer]);

const palette = ['#247c9b', '#e1a466', '#70a77d', '#9c83b5', '#bf6f7b', '#7d93bd', '#a6a060', '#619e9c'];

type Props = { rows?: any[]; title: string; experimentId?: string };

export default function ScatterPlot({ rows = [], title, experimentId }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.EChartsType | undefined>(undefined);

  useEffect(() => {
    if (!ref.current) return;
    const values = rows.filter((row) => Number.isFinite(Number(row.component_1)) && Number.isFinite(Number(row.component_2)));
    if (!values.length) return;
    const chart = echarts.init(ref.current);
    chartRef.current = chart;
    chart.setOption({
      animation: false,
      grid: { left: 44, right: 18, top: 20, bottom: 38 },
      tooltip: { trigger: 'item', formatter: (params: any) => `用户 ${params.data.userId ?? '—'}<br/>(${params.value[0]}, ${params.value[1]})` },
      xAxis: { name: '分量 1', nameLocation: 'middle', nameGap: 28, type: 'value', scale: true, splitLine: { lineStyle: { color: '#e4ebef' } } },
      yAxis: { name: '分量 2', nameLocation: 'middle', nameGap: 34, type: 'value', scale: true, splitLine: { lineStyle: { color: '#e4ebef' } } },
      series: [{
        type: 'scatter',
        symbolSize: 7,
        data: values.map((row) => ({ value: [Number(row.component_1), Number(row.component_2)], userId: row.UserID, itemStyle: { color: palette[Number(row.kmeans) % palette.length] || palette[0], opacity: 0.68 } })),
      }],
    });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(ref.current);
    return () => { observer.disconnect(); chart.dispose(); chartRef.current = undefined; };
  }, [rows]);

  const download = () => {
    const url = chartRef.current?.getDataURL({ type: 'png', pixelRatio: 2, backgroundColor: '#fff' });
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title.replace(/\s+/g, '-')}-${experimentId || 'experiment'}.png`;
    link.click();
  };

  return <div className="plot-card">
    <div className="plot-heading"><div><strong>{title}</strong><span>{count(rows.length)} 个用户坐标</span></div><button className="link-button" onClick={download} type="button">下载 PNG</button></div>
    <div className="plot" ref={ref} role="img" aria-label={`${title} 用户前两个分量的散点图`} />
    <p className="plot-note">颜色对应原始画像空间的 K-Means 群体。</p>
  </div>;
}
