import { useState } from 'react';
import { Alert, Button, Card, Collapse, Descriptions, Divider, Empty, List, Select, Space, Tag, Typography } from 'antd';
import { DownloadOutlined, PlayCircleOutlined } from '@ant-design/icons';
import { api, post } from '../api';
import { Bootstrap, Job } from '../types';
import { count, fileSize, when } from '../format';

type Props = { data: Bootstrap | null; onRefresh: () => Promise<any>; disabled?: boolean };

export default function WorkspacePanel({ data, onRefresh, disabled }: Props) {
  const [training, setTraining] = useState(false);
  const [status, setStatus] = useState('');
  if (!data) return <Card loading />;
  const cleanRows = data.versions?.clean || [];
  const experimentRows = data.versions?.experiment || [];
  const source = cleanRows.find((item) => item.task_id === data.experiment?.source_task_id);
  const notices = [...(data.version_errors || [])];
  if (!data.deepseek_configured) notices.push('请配置 DeepSeek API 后再开始分析。');
  if (!data.model_ready) notices.push(data.quality ? '选择已有分析实验，或使用清洗数据训练新实验。' : '请先执行数据清洗，再训练模型。');
  const choose = async (kind: 'clean' | 'experiment', id: string) => {
    if (!id) return;
    try { await post('/api/selection', { kind, id }); setStatus(kind === 'clean' ? '已切换清洗数据，当前分析实验保持不变。' : '已切换分析实验，后续问题使用此实验。'); await onRefresh(); }
    catch (error) { setStatus(error instanceof Error ? error.message : '版本切换失败。'); }
  };
  const train = async () => {
    if (training || !data.selection.clean_task_id) return;
    setTraining(true); setStatus(`正在使用 ${when(data.quality?.created_at)} 的清洗结果训练…`);
    try {
      const result = await post<{ job_id: string }>('/api/train', { clean_task_id: data.selection.clean_task_id });
      let job: Job = { state: 'running' };
      do { await new Promise((resolve) => setTimeout(resolve, 1400)); job = await api<Job>(`/api/jobs/${result.job_id}`); if (job.state === 'running') setStatus(job.stage || '正在训练六种分析模型…'); } while (job.state === 'running');
      setStatus(job.state === 'failed' ? job.error || '训练未完成。' : '训练完成，可在“分析实验”中选择新结果。');
      await onRefresh();
    } catch (error) { setStatus(error instanceof Error ? error.message : '训练失败。'); }
    finally { setTraining(false); }
  };
  const artifactGroups = [
    { title: '报告', items: (data.artifacts || []).filter((item) => item.filename.endsWith('.json')) },
    { title: '数据与模型', items: (data.artifacts || []).filter((item) => !item.filename.endsWith('.json')) },
  ];
  return <div className="workspace-panel">
    {notices.length > 0 && <Alert type="warning" showIcon message={notices.join(' ')} />}
    <Card title="版本选择" size="small" className="workspace-card">
      <Typography.Paragraph type="secondary">清洗数据与分析实验独立管理，可切换已有版本复用结果。</Typography.Paragraph>
      <Typography.Text strong>清洗数据</Typography.Text>
      <Select aria-label="选择清洗数据版本" value={data.selection.clean_task_id} onChange={(id) => choose('clean', id)} disabled={disabled || training} className="full-width" placeholder="尚无清洗结果" options={cleanRows.map((item) => ({ value: item.task_id, disabled: !item.available, label: `${when(item.created_at)} · ${count(item.ratings)} 条评分${item.available ? '' : '（文件缺失）'}` }))} />
      <Typography.Paragraph type="secondary" className="field-help">用于质量查询、清洗报告下载和下一次训练。</Typography.Paragraph>
      <Typography.Text strong>分析实验</Typography.Text>
      <Select aria-label="选择分析实验版本" value={data.selection.experiment_id} onChange={(id) => choose('experiment', id)} disabled={disabled || training} className="full-width" placeholder="尚无训练结果" options={experimentRows.map((item) => ({ value: item.experiment_id, disabled: !item.available, label: `${when(item.created_at)} · ${item.components} 维 · ${item.clusters.kmeans} 群${item.available ? '' : '（文件缺失）'}` }))} />
      <Typography.Paragraph type="secondary" className="field-help">{source ? `训练来源：${when(source.created_at)} 的清洗结果。` : '完成训练后，在这里选择用于预测、分群和降维的实验。'}</Typography.Paragraph>
      <Button block icon={<PlayCircleOutlined />} onClick={train} loading={training} disabled={disabled || !data.quality?.available || !data.selection.clean_task_id}>开始训练六种模型</Button>
      {status && <Typography.Paragraph className="workspace-status">{status}</Typography.Paragraph>}
    </Card>
    <Card title="当前数据" size="small" className="workspace-card">
      <Descriptions size="small" column={1} items={[
        { key: 'clean', label: '清洗版本', children: data.quality?.data_version || '—' },
        { key: 'experiment', label: '实验版本', children: data.experiment?.experiment_id || '—' },
        { key: 'source', label: '训练数据', children: data.experiment?.data_version || '—' },
        { key: 't1', label: '训练截止 T1', children: data.quality?.boundaries?.T1 || '—' },
        { key: 't2', label: '验证截止 T2', children: data.quality?.boundaries?.T2 || '—' },
        { key: 'split', label: '训练 / 验证 / 测试', children: data.quality?.split_counts ? Object.values(data.quality.split_counts).map(count).join(' / ') : '—' },
      ]} />
      <Collapse ghost items={[{ key: 'ids', label: '查看完整版本编号', children: <pre>{JSON.stringify(data.selection, null, 2)}</pre> }]} />
    </Card>
    <Card title="可下载资料" size="small" className="workspace-card">
      {artifactGroups.map((group) => <div key={group.title}><Typography.Text strong>{group.title}</Typography.Text>{group.items.length ? <List size="small" dataSource={group.items} renderItem={(item) => <List.Item actions={[<Button type="link" size="small" icon={<DownloadOutlined />} href={item.url} download>下载</Button>]}><List.Item.Meta title={item.label} description={fileSize(item.size)} /></List.Item>} /> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="完成清洗或训练后可下载" />}</div>)}
    </Card>
  </div>;
}
