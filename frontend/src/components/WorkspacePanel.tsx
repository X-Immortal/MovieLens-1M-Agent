import { useState } from 'react';
import { Alert, Button, Card, Collapse, Descriptions, Empty, InputNumber, List, Segmented, Select, Tag, Typography } from 'antd';
import { ApartmentOutlined, CheckOutlined, CopyOutlined, DownloadOutlined, PlayCircleOutlined } from '@ant-design/icons';
import { api, post } from '../api';
import { Bootstrap, Job } from '../types';
import { count, fileSize, pct, when } from '../format';

export type WorkspaceTab = 'versions' | 'graph' | 'files';

type Props = {
  data: Bootstrap | null;
  activeTab?: WorkspaceTab;
  onTabChange?: (tab: WorkspaceTab) => void;
  onRefresh: () => Promise<any>;
  onOpenGraph: (node?: string) => void;
  disabled?: boolean;
};

export default function WorkspacePanel({ data, activeTab = 'versions', onTabChange, onRefresh, onOpenGraph, disabled }: Props) {
  const [training, setTraining] = useState(false);
  const [graphBuilding, setGraphBuilding] = useState(false);
  const [highRating, setHighRating] = useState<number>(4);
  const [minSupport, setMinSupport] = useState<number>(5);
  const [topK, setTopK] = useState<number>(20);
  const [copiedIds, setCopiedIds] = useState(false);
  const [status, setStatus] = useState<{ type: 'info' | 'success' | 'error'; text: string } | null>(null);
  if (!data) return <Card loading />;
  const cleanRows = data.versions?.clean || [];
  const experimentRows = data.versions?.experiment || [];
  const graphRows = data.versions?.graph || [];
  const source = cleanRows.find((item) => item.task_id === data.experiment?.source_task_id);
  const sourceAligned = Boolean(
    data.selection.clean_task_id &&
    data.selection.experiment_id &&
    data.experiment?.source_task_id === data.selection.clean_task_id
  );
  const notices = [...(data.version_errors || [])];
  if (!data.deepseek_configured) notices.push('请配置 DeepSeek API 后再开始分析。');
  if (!data.model_ready) notices.push(data.quality ? '选择已有分析实验，或使用清洗数据训练新实验。' : '请先执行数据清洗，再训练模型。');
  const choose = async (kind: 'clean' | 'experiment' | 'graph', id: string) => {
    if (!id) return;
    try {
      await post('/api/selection', { kind, id });
      setStatus({
        type: 'info',
        text: kind === 'clean'
          ? '已切换清洗数据，当前分析实验与图谱选择保持不变。'
          : kind === 'experiment'
            ? '已切换分析实验，后续问题使用此实验。'
            : '已切换知识图谱版本，后续推荐与图分析使用此图谱。',
      });
      await onRefresh();
    } catch (error) {
      setStatus({ type: 'error', text: error instanceof Error ? error.message : '版本切换失败。' });
    }
  };
  const train = async () => {
    if (training || !data.selection.clean_task_id) return;
    setTraining(true);
    setStatus({ type: 'info', text: `正在使用 ${when(data.quality?.created_at)} 的清洗结果训练…` });
    try {
      const result = await post<{ job_id: string }>('/api/train', { clean_task_id: data.selection.clean_task_id });
      let job: Job = { state: 'running' };
      do {
        await new Promise((resolve) => setTimeout(resolve, 1400));
        job = await api<Job>(`/api/jobs/${result.job_id}`);
        if (job.state === 'running') setStatus({ type: 'info', text: job.stage || '正在训练六种分析模型…' });
      } while (job.state === 'running');
      setStatus(job.state === 'failed'
        ? { type: 'error', text: job.error || '训练未完成。' }
        : { type: 'success', text: '训练完成，可在“分析实验”中选择新结果。' });
      await onRefresh();
    } catch (error) {
      setStatus({ type: 'error', text: error instanceof Error ? error.message : '训练失败。' });
    } finally {
      setTraining(false);
    }
  };
  const buildGraph = async () => {
    if (graphBuilding) return;
    setGraphBuilding(true);
    setStatus({ type: 'info', text: `正在构建知识图谱（高分 ≥ ${highRating}，支撑 ≥ ${minSupport}，Top-${topK}）…` });
    try {
      const result = await post<{ job_id: string }>('/api/graph/build', {
        clean_task_id: data.selection.clean_task_id,
        experiment_id: data.selection.experiment_id,
        high_rating: highRating,
        min_support: minSupport,
        top_k: topK,
      });
      let job: Job = { state: 'running' };
      do {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        job = await api<Job>(`/api/jobs/${result.job_id}`);
        if (job.state === 'running') setStatus({ type: 'info', text: job.stage || '正在构建知识图谱…' });
      } while (job.state === 'running');
      if (job.state === 'failed') {
        setStatus({ type: 'error', text: job.error || '图谱构建失败。' });
      } else {
        if (job.graph_id) {
          try {
            await post('/api/selection', { kind: 'graph', id: job.graph_id });
            setStatus({ type: 'success', text: `知识图谱构建完成并已切换至 ${job.graph_id}。` });
          } catch (selectErr) {
            setStatus({ type: 'error', text: selectErr instanceof Error ? selectErr.message : '图谱已构建但校验未通过，未自动切换。' });
          }
        } else {
          setStatus({ type: 'success', text: '知识图谱构建完成。' });
        }
      }
      await onRefresh();
    } catch (error) {
      setStatus({ type: 'error', text: error instanceof Error ? error.message : '图谱构建失败。' });
    } finally {
      setGraphBuilding(false);
    }
  };
  const reports = (data.artifacts || []).filter((item) => item.filename.endsWith('.json'));
  const dataFiles = (data.artifacts || []).filter((item) => !item.filename.endsWith('.json'));
  const downloadList = (items: any[]) => items.length
    ? <List size="small" dataSource={items} renderItem={(item) => (
      <List.Item actions={[<Button type="link" size="small" icon={<DownloadOutlined />} href={item.url} download key="download">下载</Button>]}>
        <List.Item.Meta title={item.label} description={fileSize(item.size)} />
      </List.Item>
    )} />
    : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="完成清洗、训练或图谱构建后可下载" />;

  const versionJson = JSON.stringify({
    ...data.selection,
    graph_id: data.selection.graph_id || data.graph?.graph_id,
    clean_version: data.quality?.data_version,
  }, null, 2);
  const copyVersionIds = async () => {
    if (!navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(versionJson);
      setCopiedIds(true);
      setTimeout(() => setCopiedIds(false), 1500);
    } catch {
      // Ignore clipboard error.
    }
  };

  return <div className="workspace-panel">
    {notices.length > 0 && <Alert type="warning" showIcon message={notices.join(' ')} />}
    {status && <Alert type={status.type} showIcon closable onClose={() => setStatus(null)} message={status.text} />}
    <div className="workspace-tabs">
      <Segmented
        block
        value={activeTab}
        onChange={(value) => onTabChange?.(value as WorkspaceTab)}
        options={[
          { value: 'versions', label: '版本训练' },
          { value: 'graph', label: '知识图谱' },
          { value: 'files', label: '报告文件' },
        ]}
      />
    </div>

    {activeTab === 'versions' && (
      <div className="workspace-tab-body">
        <div className="workspace-section">
          <Typography.Text strong>清洗数据</Typography.Text>
          <Select aria-label="选择清洗数据版本" value={data.selection.clean_task_id} onChange={(id) => choose('clean', id)} disabled={disabled || training} className="full-width" placeholder="尚无清洗结果" options={cleanRows.map((item) => ({ value: item.task_id, disabled: !item.available, label: `${when(item.created_at)} · ${count(item.ratings)} 条评分${item.available ? '' : '（文件缺失）'}` }))} />
          <Typography.Paragraph type="secondary" className="field-help">用于质量查询、清洗报告下载和下一次训练。</Typography.Paragraph>
          <Typography.Text strong>分析实验</Typography.Text>
          <Select aria-label="选择分析实验版本" value={data.selection.experiment_id} onChange={(id) => choose('experiment', id)} disabled={disabled || training} className="full-width" placeholder="尚无训练结果" options={experimentRows.map((item) => ({ value: item.experiment_id, disabled: !item.available, label: `${when(item.created_at)} · ${item.components} 维 · ${item.clusters.kmeans} 群${item.available ? '' : '（文件缺失）'}` }))} />
          <Typography.Paragraph type="secondary" className="field-help">{source ? `训练来源：${when(source.created_at)} 的清洗结果。` : '完成训练后，在这里选择用于预测、分群和降维的实验。'}</Typography.Paragraph>
          <Button type={!data.model_ready ? 'primary' : 'default'} block icon={<PlayCircleOutlined />} onClick={train} loading={training} disabled={disabled || !data.quality?.available || !data.selection.clean_task_id}>开始训练六种模型</Button>
        </div>
        <div className="workspace-section">
          <Typography.Text strong className="workspace-subhead">当前数据切分</Typography.Text>
          <Descriptions size="small" column={1} items={[
            { key: 't1', label: '训练截止 T1', children: data.quality?.boundaries?.T1 || '—' },
            { key: 't2', label: '验证截止 T2', children: data.quality?.boundaries?.T2 || '—' },
            { key: 'split', label: '训练 / 验证 / 测试', children: data.quality?.split_counts ? Object.values(data.quality.split_counts).map(count).join(' / ') : '—' },
          ]} />
        </div>
      </div>
    )}

    {activeTab === 'graph' && (
      <div className="workspace-tab-body">
        <div className="workspace-section">
          <Typography.Text strong>图谱版本</Typography.Text>
          <Select
            aria-label="选择知识图谱版本"
            value={data.selection.graph_id}
            onChange={(id) => choose('graph', id)}
            disabled={disabled || training || graphBuilding}
            className="full-width"
            placeholder="尚无知识图谱"
            options={graphRows.map((item) => ({
              value: item.graph_id,
              disabled: !item.available,
              label: `${when(item.created_at)} · 高分≥${item.config?.high_rating ?? 4} · 支撑≥${item.config?.min_support ?? 5} · Top-${item.config?.top_k ?? 20}${item.available ? (item.matches_selection ? '' : '（来源不同）') : '（不可用）'}`,
            }))}
          />
          <Typography.Paragraph type="secondary" className="field-help">支持同一清洗/实验数据按不同阈值构建多版图谱并切换对照。</Typography.Paragraph>
          {data.graph?.available ? <>
            <Descriptions size="small" column={1} items={[
              { key: 'built', label: '构建时间', children: when(data.graph.built_at) },
              { key: 'cfg', label: '投影参数', children: `高分 ≥ ${data.graph.config?.high_rating ?? 4} · 支撑 ≥ ${data.graph.config?.min_support ?? 5} · Top-${data.graph.config?.top_k ?? 20}` },
              { key: 'counts', label: '实体 / 关系', children: `${count(data.graph.counts?.nodes)} / ${count(data.graph.counts?.edges)}（相似边 ${count(data.graph.counts?.similarity_edges)}）` },
              { key: 'coverage', label: '类型 / 画像覆盖', children: `${pct(data.graph.coverage?.movies_with_genre)} / ${pct(data.graph.coverage?.users_with_profile ?? data.graph.coverage?.users_with_cluster)}` },
              { key: 'validation', label: '校验与对齐', children: <>{data.graph.validation?.ok ? <Tag color="green">校验通过</Tag> : <Tag color="red">校验未通过</Tag>}{data.graph.matches_selection ? <Tag color="blue">版本一致</Tag> : <Tag color="orange">需重建</Tag>}</> },
            ]} />
            {data.graph.validation?.ok === false && <Alert type="error" showIcon message="图谱校验未通过，上层推荐、图挖掘与链接分析已阻止运行。" style={{ marginBottom: 12 }} />}
            {!data.graph.matches_selection && <Alert type="warning" showIcon message="图谱与当前清洗数据/实验不一致，请切换或重建后再使用图谱任务。" style={{ marginBottom: 12 }} />}
            <div className="workspace-actions">
              <Button type="primary" block icon={<ApartmentOutlined />} onClick={() => onOpenGraph()} disabled={data.graph.validation?.ok === false}>浏览知识图谱</Button>
            </div>
          </> : (
            <Alert type="info" showIcon message="尚未构建知识图谱" description="推荐、图挖掘与链接分析需要先构建图谱。" style={{ marginBottom: 12 }} />
          )}
        </div>
        <div className="workspace-section">
          <Typography.Text strong className="workspace-subhead">构建与参数调优</Typography.Text>
          <div className="graph-tuning-grid">
            <label className="tuning-field">
              <span>高分阈值</span>
              <InputNumber min={1} max={5} value={highRating} onChange={(v) => setHighRating(Number(v) || 4)} disabled={disabled || training || graphBuilding} size="small" />
            </label>
            <label className="tuning-field">
              <span>最小支撑数</span>
              <InputNumber min={1} max={100} value={minSupport} onChange={(v) => setMinSupport(Number(v) || 5)} disabled={disabled || training || graphBuilding} size="small" />
            </label>
            <label className="tuning-field">
              <span>相似邻居 Top-K</span>
              <InputNumber min={1} max={100} value={topK} onChange={(v) => setTopK(Number(v) || 20)} disabled={disabled || training || graphBuilding} size="small" />
            </label>
          </div>
          {!sourceAligned && (
            <Typography.Paragraph type="warning" className="field-help">当前所选实验并非基于当前清洗数据训练，请先在“版本训练”对齐来源。</Typography.Paragraph>
          )}
          <Button type={data.graph?.available ? 'default' : 'primary'} block icon={<PlayCircleOutlined />} onClick={buildGraph} loading={graphBuilding} disabled={disabled || training || !sourceAligned || !data.model_ready}>
            {data.graph?.available ? '按当前参数构建新图谱' : '构建知识图谱'}
          </Button>
        </div>
      </div>
    )}

    {activeTab === 'files' && (
      <div className="workspace-tab-body">
        <div className="workspace-section">
          <Typography.Text strong className="workspace-subhead">分析报告（{reports.length}）</Typography.Text>
          {downloadList(reports)}
        </div>
        <div className="workspace-section">
          <Typography.Text strong className="workspace-subhead">数据产物（{dataFiles.length}）</Typography.Text>
          {downloadList(dataFiles)}
        </div>
        <div className="workspace-section">
          <Collapse ghost items={[{
            key: 'ids',
            label: '完整版本编号与溯源',
            children: <>
              <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 6 }}>
                <Button size="small" type="text" icon={copiedIds ? <CheckOutlined /> : <CopyOutlined />} onClick={copyVersionIds}>{copiedIds ? '已复制' : '复制 JSON'}</Button>
              </div>
              <pre>{versionJson}</pre>
            </>,
          }]} />
        </div>
      </div>
    )}
  </div>;
}
