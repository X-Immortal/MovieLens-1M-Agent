import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { Button, Collapse, Descriptions, Input, Spin, Table, Tag, Tooltip, Typography } from 'antd';
import { BulbOutlined, CheckOutlined, CopyOutlined, EditOutlined, ReloadOutlined, SyncOutlined } from '@ant-design/icons';
import ScatterPlot from './ScatterPlot';
import { GraphStatusResult, LinkResult, MiningResult, RecommendationResult } from './GraphResults';
import { algorithmName, count, num, pct, versionTime, when } from '../format';
import { Answer, Job, SessionMessage, ThinkingStep } from '../types';

const { Paragraph, Text } = Typography;

const columns = (titles: string[]) => titles.map((title, index) => ({ title, dataIndex: `c${index}`, key: `c${index}`, render: (value: unknown) => value ?? '—' }));
const table = (titles: string[], rows: any[][], key: string) => <Table className="compact-table" size="small" pagination={false} rowKey={(_, index) => `${key}-${index}`} columns={columns(titles)} dataSource={rows.map((row) => Object.fromEntries(row.map((value, index) => [`c${index}`, value])))} />;

export const welcomePrompts = [
  { tag: '推荐对比 · 迭代三', prompt: '分别用 UUCF 和 IICF 为用户 1 推荐 5 部电影（排除恐怖片），并对比推荐依据和离线指标' },
  { tag: '推荐调参 · 迭代三', prompt: '把 UUCF 的邻居数 k_neighbors 调成 20、min_common 调成 5，再给用户 1 推荐 5 部并对比参数变化' },
  { tag: '图挖掘 · 迭代三', prompt: '用 K-Means 和 Ward 层次聚类做 8 个电影社区发现，聚焦电影 2571，对比模块度和轮廓系数' },
  { tag: '链接分析 · 迭代三', prompt: '运行 PageRank 看前 5 名，再以电影 2571 为起点做随机游走，最后看 Comedy 主题最相关电影' },
  { tag: '评分预测 · 迭代二', prompt: '用户 1 会给电影 1 打高分吗？' },
  { tag: '用户分群 · 迭代二', prompt: '比较 K-Means 与层次聚类的用户群体。' },
  { tag: '降维对比 · 迭代二', prompt: '比较 PCA 与 SVD 的二维降维结果。' },
  { tag: '数据质量 · 迭代一', prompt: '清洗前后的数据质量有什么变化？' },
];

const followUpsByTask: Record<string, string[]> = {
  recommendation: [
    '把 UUCF 的邻居数 k_neighbors 调成 20、min_common 调成 5，再给用户 1 推荐 5 部并对比',
    '改用 Item-Item（top_k_similar=5，min_common=5）推荐 5 部并说明依据',
  ],
  mining: ['改用 Louvain 算法按模块度最大化发现社区', '把社区数改成 6 个再比较一次'],
  link: ['用随机游走从 Matrix (2571) 出发找出最相关电影', '列出 Drama 主题最相关的 5 部电影'],
  classification: ['查看逻辑回归与决策树的全部测试集指标'],
  clustering: ['查看用户 1 与用户 2 在两种聚类中的分布差异'],
  reduction: ['对比 PCA 与 SVD 在前二维上的方差保留比例'],
  quality: ['展示清洗后训练、验证、测试集的时间边界与计数'],
};

function prose(text?: string) {
  if (!text?.trim()) return null;
  const blocks: ReactNode[] = [];
  let paragraph: string[] = [];
  let list: string[] = [];
  const flushParagraph = () => { if (paragraph.length) blocks.push(<Paragraph key={`p-${blocks.length}`}>{paragraph.map((line, index) => <span key={index}>{index > 0 && <br />}{line}</span>)}</Paragraph>); paragraph = []; };
  const flushList = () => { if (list.length) blocks.push(<ul key={`l-${blocks.length}`}>{list.map((line) => <li key={line}>{line}</li>)}</ul>); list = []; };
  for (const line of text.trim().split('\n')) {
    if (!line.trim()) { flushParagraph(); flushList(); }
    else if (/^\s*[-•]\s+/.test(line)) { flushParagraph(); list.push(line.replace(/^\s*[-•]\s+/, '')); }
    else { flushList(); paragraph.push(line); }
  }
  flushParagraph(); flushList();
  return <div className="answer-prose">{blocks}</div>;
}

function resultGroups(answer: Answer) {
  const groups = new Map<string, { task: string; results: any[] }>();
  for (const item of answer.results || []) {
    const task = item.task || answer.task;
    const selected = item.selected_users?.map((row: any) => row.UserID) || (item.UserID ? [item.UserID] : []);
    const key = [task, JSON.stringify(selected), item.MovieID || '', item.components || ''].join(':');
    if (!groups.has(key)) groups.set(key, { task, results: [] });
    groups.get(key)!.results.push(item);
  }
  const all = [...groups.values()];
  const hasAnalysisTask = all.some((group) => group.task !== 'graph');
  if (!hasAnalysisTask) return all;
  return all.filter((group) => group.task !== 'graph' || group.results.some((item) => item.available === false));
}

function ThinkingBox({ steps, durationMs, thinkingEnabled, live, startedAt, stage }: {
  steps: ThinkingStep[];
  durationMs?: number;
  thinkingEnabled?: boolean;
  live?: boolean;
  startedAt?: number;
  stage?: string;
}) {
  const [expanded, setExpanded] = useState(Boolean(live));
  const [elapsed, setElapsed] = useState(0);
  const reasoningBoxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (live) setExpanded(true);
  }, [live]);

  useEffect(() => {
    if (!live) return;
    const baseMs = startedAt ? startedAt * 1000 : Date.now();
    const tick = () => setElapsed(Math.max(0, (Date.now() - baseMs) / 1000));
    tick();
    const id = window.setInterval(tick, 100);
    return () => window.clearInterval(id);
  }, [live, startedAt]);

  const latestRound = steps[steps.length - 1]?.round;
  const latestReasoning = steps[steps.length - 1]?.reasoning || '';

  useEffect(() => {
    if (live && reasoningBoxRef.current) {
      reasoningBoxRef.current.scrollTop = reasoningBoxRef.current.scrollHeight;
    }
  }, [live, latestRound, latestReasoning]);

  if (!steps.length && !live) {
    if (thinkingEnabled === false || (thinkingEnabled === undefined && durationMs === undefined)) return null;
    const sec = durationMs !== undefined ? ` · ${(durationMs / 1000).toFixed(1)}s` : '';
    return <div className="thinking-empty-note"><BulbOutlined /><span>直接作答{sec}</span></div>;
  }
  const totalCalls = steps.reduce((acc, step) => acc + (step.calls?.length || 0), 0);
  const durationLabel = live
    ? `${elapsed.toFixed(1)}s`
    : durationMs !== undefined
      ? `${(durationMs / 1000).toFixed(1)}s`
      : '';

  const label = <span className="thinking-title">
    {live ? <span className="thinking-pulse" aria-hidden="true" /> : <BulbOutlined />}
    <span>{live ? (stage || '正在推理') : '推理过程'}</span>
    <span className="thinking-meta">
      {[
        steps.length ? `${steps.length} 轮` : '',
        totalCalls > 0 ? `${totalCalls} 次工具` : '',
        durationLabel,
      ].filter(Boolean).join(' · ')}
    </span>
    {live && <Tag color="processing">思考中</Tag>}
  </span>;

  return <Collapse
    ghost
    className={`thinking-box${live ? ' is-live' : ''}`}
    activeKey={expanded ? ['thinking'] : []}
    onChange={(keys) => setExpanded(Array.isArray(keys) ? keys.includes('thinking') : keys === 'thinking')}
    items={[{
      key: 'thinking',
      label,
      children: <div className="thinking-rounds">
        {steps.length === 0 && live && (
          <div className="thinking-wait">正在启动推理<span className="thinking-cursor" aria-hidden="true" /></div>
        )}
        {steps.map((step, idx) => {
          const isCurrent = Boolean(live) && idx === steps.length - 1;
          const isStreamingText = isCurrent && !step.calls?.length && !step.note;
          return (
            <div className={`thinking-round${isCurrent ? ' is-current' : ''}`} key={step.round}>
              <div className="thinking-round-head">
                {isCurrent && <span className="round-live-dot" aria-hidden="true" />}
                <span>第 {step.round} 轮</span>
              </div>
              {(step.reasoning || isStreamingText) && (
                <div className="thinking-reasoning" ref={isCurrent ? reasoningBoxRef : undefined}>
                  {step.reasoning || (isCurrent ? '正在整理思路' : '')}
                  {isStreamingText && <span className="thinking-cursor" aria-hidden="true" />}
                </div>
              )}
              {step.note && <div className="thinking-note">{step.note}</div>}
              {step.calls && step.calls.length > 0 && (
                <div className="thinking-calls">
                  {step.calls.map((call, cidx) => (
                    <div className="thinking-call" key={call.id || cidx}>
                      {call.status === 'running' ? (
                        <Tag color="processing" icon={<SyncOutlined spin />}>执行中</Tag>
                      ) : (
                        <Tag color={call.status === 'completed' ? 'green' : 'red'}>{call.status === 'completed' ? '完成' : '失败'}</Tag>
                      )}
                      <span className="thinking-call-name">{algorithmName(call.name)}</span>
                      <code className="thinking-call-args">{JSON.stringify(call.arguments || {})}</code>
                      {call.error && <span className="thinking-call-err">· {call.error}</span>}
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>,
    }]}
  />;
}

function QualityResult({ report }: { report: any }) {
  const quality = report.quality || {};
  if (!quality.before || !quality.after) return <RawDetails data={report} />;
  const labels: Record<string, string> = { Accurate: '准确性', Complete: '完整性', Unique: '唯一性', 'Up-to-date': '时效性', Consistent: '一致性' };
  const tables: Record<string, string> = { users: '用户', movies: '电影', ratings: '评分' };
  return <>
    <Typography.Title level={5}>清洗前后质量评分</Typography.Title>
    {table(['维度', '清洗前', '清洗后', '变化'], Object.keys(quality.before).map((key) => [labels[key] || key, num(quality.before[key], 2), num(quality.after[key], 2), `${quality.after[key] - quality.before[key] >= 0 ? '+' : ''}${num(quality.after[key] - quality.before[key], 2)}`]), 'quality-score')}
    <Typography.Title level={5}>数据处置</Typography.Title>
    {table(['数据', '清洗前', '清洗后', '修复', '去重', '冲突隔离', '无效隔离'], Object.entries(report.cleaning || {}).map(([name, row]: [string, any]) => [tables[name] || name, quality.summaries?.before?.[name]?.total, row.cleaned, row.repaired, row.duplicates, row.conflicts, row.rejected]), 'cleaning-actions')}
  </>;
}

function ClassificationResult({ results }: { results: any[] }) {
  const first = results[0];
  if (first.positive_probability === undefined) return <><Typography.Title level={5}>分类模型测试集指标</Typography.Title>{table(['模型', 'Precision', 'Recall', 'F1', 'ROC-AUC'], results.map((item) => { const metrics = item.test_metrics || item.test || {}; return [algorithmName(item.tool), num(metrics.precision), num(metrics.recall), num(metrics.f1), num(metrics.roc_auc)]; }), 'classification-metrics')}</>;
  return <>
    <Typography.Title level={5}>高分预测</Typography.Title>
    <Descriptions size="small" column={2} items={[{ key: 'movie', label: '电影', children: first.movie_title }, { key: 'user', label: '用户 / 电影', children: `${first.UserID} / ${first.MovieID}` }]} />
    {table(['模型', '高分概率', '阈值', '预测结果'], results.map((item) => [algorithmName(item.tool), pct(item.positive_probability), pct(item.threshold), item.predicted_high_rating ? '高分' : '非高分']), 'classification-predict')}
    <Text type="secondary">评分 ≥ 4 为高分{first.target_pair_in_training ? '；已扣除训练期该条历史评分。' : '。'}</Text>
    {[...new Set(results.map((item) => item.history_warning).filter(Boolean))].map((warning) => <Typography.Paragraph type="warning" key={warning}>{warning}</Typography.Paragraph>)}
  </>;
}

function ClusteringResult({ results }: { results: any[] }) {
  const first = results[0];
  if (first.tool === 'kmeans_genre_evaluate') {
    return <>
      <Typography.Title level={5}>电影类型专项 K-Means 聚类评估</Typography.Title>
      {table(
        ['类型', '拟合/验证/测试', '选定 K', '验证轮廓', '测试轮廓', '平均平方簇心距', '需核查/抽查', '最差抽查用户'],
        results.map((item) => [
          item.genre,
          item.split_counts ? `${item.split_counts.fit}/${item.split_counts.val}/${item.split_counts.test}` : '—',
          item.selected_k ?? '异常',
          item.val_silhouette !== null && item.val_silhouette !== undefined ? num(item.val_silhouette, 4) : '—',
          item.test_metrics?.test_silhouette !== null && item.test_metrics?.test_silhouette !== undefined ? num(item.test_metrics.test_silhouette, 4) : '—',
          item.test_metrics?.test_mean_sq_centroid_distance !== undefined ? num(item.test_metrics.test_mean_sq_centroid_distance, 5) : '—',
          item.audit_summary ? `${item.audit_summary.needs_review_count}/${item.audit_summary.sampled_count}` : '—',
          item.audit_summary?.worst_user_id ? `${item.audit_summary.worst_user_id} (${num(item.audit_summary.worst_silhouette, 4)})` : '—',
        ]),
        'genre-kmeans',
      )}
    </>;
  }
  return <>
    <Typography.Title level={5}>用户群体</Typography.Title>
    {table(['算法', '群体数', '轮廓系数', ...(first.UserID ? [`用户 ${first.UserID} 的群体`] : [])], results.map((item) => [algorithmName(item.tool), item.n_clusters, num(item.silhouette, 5), ...(first.UserID ? [item.cluster] : [])]), 'clustering')}
    {first.selected_users && table(['用户', ...results.map((item) => algorithmName(item.tool))], first.selected_users.map((row: any) => [row.UserID, ...results.map((item) => item.selected_users?.find((user: any) => user.UserID === row.UserID)?.cluster)]), 'selected-clusters')}
    <Text type="secondary">训练期 {count(first.users)} 名用户画像。</Text>
    {[...new Set(results.map((item) => item.history_warning).filter(Boolean))].map((warning) => <Typography.Paragraph type="warning" key={warning}>{warning}</Typography.Paragraph>)}
  </>;
}

function ReductionResult({ results }: { results: any[] }) {
  const first = results[0];
  if (first.tool === 'pca_genre_evaluate') {
    return <>
      <Typography.Title level={5}>电影类型专项 PCA 降维与近邻验收</Typography.Title>
      {table(
        ['类型', '拟合/验证/测试', '推荐维数', '压缩比例', '测试保留率', '测试 RMSE', '验收状态', '回退候选/抽查', '最差抽查用户'],
        results.map((item) => [
          item.genre,
          item.split_counts ? `${item.split_counts.fit}/${item.split_counts.val}/${item.split_counts.test}` : '—',
          item.recommended_dim ?? '异常',
          item.compression_ratio !== null && item.compression_ratio !== undefined ? pct(item.compression_ratio) : '—',
          item.test_metrics?.test_retention_rate !== undefined ? pct(item.test_metrics.test_retention_rate) : '—',
          item.test_metrics?.test_reconstruction_rmse !== undefined ? num(item.test_metrics.test_reconstruction_rmse, 5) : '—',
          item.acceptance_status || '—',
          item.audit_summary ? `${item.audit_summary.fallback_candidate_count}/${item.audit_summary.sampled_count}` : '—',
          item.audit_summary?.worst_user_id ? `${item.audit_summary.worst_user_id} (${item.audit_summary.worst_retained_count}/10)` : '—',
        ]),
        'genre-pca',
      )}
    </>;
  }
  return <>
    <Typography.Title level={5}>降维结果</Typography.Title>
    <Text type="secondary">{first.original_dimensions} 维压缩到 {first.components} 维，覆盖 {count(first.coordinate_count)} 名用户。</Text>
    {table(['方法', '方差保留', '重构误差'], results.map((item) => [algorithmName(item.tool), pct(item.explained_variance_ratio_sum), num(item.reconstruction_mse, 5)]), 'reduction-metrics')}
    {results.filter((item) => item.retention_threshold !== undefined).map((item) => <Paragraph type={item.retention_met ? undefined : 'warning'} key={item.tool}>{algorithmName(item.tool)}{item.retention_met ? '达到' : '未达到'}要求的 {pct(item.retention_threshold)} 方差保留比例。</Paragraph>)}
    <div className="plot-grid">{results.map((item) => <ScatterPlot key={item.tool} title={algorithmName(item.tool)} experimentId={item.experiment_id} rows={item.coordinates_sample} />)}</div>
    {results.some((item) => item.selected_users) && table(['方法', '用户', '坐标 1', '坐标 2'], results.flatMap((item) => (item.selected_users || []).map((row: any) => [algorithmName(item.tool), row.UserID, num(row.component_1), num(row.component_2)])), 'selected-coordinates')}
  </>;
}

function HistoryResult({ results }: { results: any[] }) {
  return <><Typography.Title level={5}>实验记录</Typography.Title>{table(['实验', '维数', '逻辑回归 F1', 'K-Means 轮廓系数'], results.map((item) => [versionTime(item.experiment_id), item.components, num(item.logistic_test_f1), num(item.kmeans_silhouette, 5)]), 'history')}</>;
}

function RawDetails({ data }: { data: unknown }) { return <Collapse items={[{ key: 'raw', label: '查看原始结果', children: <pre>{JSON.stringify(data, null, 2)}</pre> }]} />; }

function Evidence({ answer }: { answer: Answer }) {
  const first = answer.results?.[0];
  if (!first && !answer.tool_calls?.length) return null;
  const contexts = [...new Map((answer.results || []).filter((item: any) => item.boundaries || item.graph_basis?.source).map((item: any) => {
    const source = item.graph_basis?.source;
    const counts = item.graph_basis?.counts;
    const dataVersion = item.data_version || source?.cleaned_data_version;
    const t1 = item.boundaries?.T1 || source?.T1;
    const t2 = item.boundaries?.T2 || source?.T2;
    const rule = item.rule_version || source?.rule_version;
    const split = item.split_counts || item.time_split?.after || (counts ? { train: counts.train_ratings, validation: counts.validation_ratings, test: counts.test_ratings } : undefined);
    return [`${dataVersion}:${rule}:${t1}:${t2}`, { data_version: dataVersion, rule_version: rule, boundaries: { T1: t1, T2: t2 }, split_counts: split }];
  })).values()];
  return <Collapse className="evidence" items={[{ key: 'evidence', label: '依据与版本', children: <>
    {contexts.map((item: any) => <Descriptions key={item.data_version} size="small" column={1} title="时间切分与规则" items={[{ key: 'rule', label: '规则', children: item.rule_version }, { key: 't1', label: 'T1', children: item.boundaries.T1 }, { key: 't2', label: 'T2', children: item.boundaries.T2 }, { key: 'split', label: '训练 / 验证 / 测试', children: [item.split_counts?.train, item.split_counts?.validation, item.split_counts?.test].map(count).join(' / ') }]} />)}
    {answer.experiment_id && <Tag color="blue">实验：{answer.experiment_id}（{versionTime(answer.experiment_id)}）</Tag>}
    {answer.data_version && <Tag>清洗：{answer.data_version}</Tag>}
    <Text type="secondary" style={{ display: 'block', marginTop: 6 }}>注：用户性别、年龄、职业、邮编由自愿填写且未经核验。</Text>
    {answer.tool_calls?.length ? <Collapse items={[{ key: 'calls', label: `工具调用 JSON（${answer.tool_calls.length}）`, children: <pre>{JSON.stringify(answer.tool_calls, null, 2)}</pre> }]} /> : null}
  </> }]} />;
}

function UserMessage({ message, index, busy, onResend }: {
  message: SessionMessage;
  index: number;
  busy?: boolean;
  onResend?: (truncateIndex: number, content: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content || '');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setDraft(message.content || '');
    setEditing(false);
  }, [message.content]);

  const copyPrompt = async () => {
    if (!message.content || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard failure.
    }
  };

  const submitEdit = () => {
    const trimmed = draft.trim();
    if (!trimmed || busy || !onResend) return;
    setEditing(false);
    onResend(index, trimmed);
  };

  return <article className="message">
    <div className="message-meta">
      <span>你</span>
      {message.created_at && <span className="msg-time">{when(message.created_at)}</span>}
      <span className="msg-actions">
        {message.content && (
          <Tooltip title={copied ? '已复制' : '复制提问'}>
            <Button type="text" size="small" className="msg-action-btn" icon={copied ? <CheckOutlined /> : <CopyOutlined />} onClick={copyPrompt} aria-label="复制提问" />
          </Tooltip>
        )}
        {onResend && (
          <Tooltip title="修改问题并从此处重新生成">
            <Button type="text" size="small" className="msg-action-btn" icon={<EditOutlined />} disabled={busy} onClick={() => { setDraft(message.content || ''); setEditing((v) => !v); }} aria-label="修改重问" />
          </Tooltip>
        )}
      </span>
    </div>
    {editing ? (
      <div className="inline-edit">
        <Input.TextArea value={draft} onChange={(e) => setDraft(e.target.value)} autoSize={{ minRows: 2, maxRows: 6 }} maxLength={4000} />
        <div className="inline-edit-actions">
          <span className="inline-edit-hint">提交后将替换此轮及之后的旧结果</span>
          <Button size="small" onClick={() => setEditing(false)}>取消</Button>
          <Button size="small" type="primary" onClick={submitEdit} disabled={!draft.trim() || busy}>保存并重问</Button>
        </div>
      </div>
    ) : (
      <div className="user-text">{message.content}</div>
    )}
  </article>;
}

function AnswerCard({ answer, createdAt, prevUserIndex, prevUserContent, isLast, running, busy, onPrompt, onResend, onInspectNode }: {
  answer: Answer;
  createdAt?: string;
  prevUserIndex?: number;
  prevUserContent?: string;
  isLast: boolean;
  running?: boolean;
  busy?: boolean;
  onPrompt?: (prompt: string) => void;
  onResend?: (truncateIndex: number, content: string) => void;
  onInspectNode?: (nodeId: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const groups = resultGroups(answer);
  const textToCopy = [answer.summary, answer.explanation].filter(Boolean).join('\n\n');
  const mainTask = groups.find((g) => g.task !== 'graph')?.task || answer.task || '';
  const followUps = isLast && !running ? (followUpsByTask[mainTask] || []) : [];

  const copySummary = async () => {
    if (!textToCopy || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard failure.
    }
  };

  const steps: ThinkingStep[] = answer.thinking_steps?.length
    ? answer.thinking_steps
    : answer.tool_calls?.length
      ? [{ round: 1, calls: answer.tool_calls }]
      : [];

  return <article className="message assistant-message">
    <div className="message-meta">
      <span>MovieLens Agent</span>
      {createdAt && <span className="msg-time">{when(createdAt)}</span>}
      {answer.mode && <Tag color={answer.mode === 'ptc' ? 'purple' : 'blue'}>{answer.mode === 'ptc' ? 'PTC' : '标准模式'}</Tag>}
      {answer.token_usage && answer.token_usage.total_tokens > 0 && (
        <Tooltip title={`输入 ${answer.token_usage.prompt_tokens} / 输出 ${answer.token_usage.completion_tokens} / 模型请求 ${answer.token_usage.llm_requests} 次 / 业务工具 ${answer.token_usage.business_tool_calls} 次`}>
          <Tag>Token: {count(answer.token_usage.total_tokens)}</Tag>
        </Tooltip>
      )}
      {answer.status === 'partial' && <Tag color="orange">部分完成</Tag>}
      {answer.status === 'failed' && <Tag color="red">分析未完成</Tag>}
      <span className="msg-actions">
        {textToCopy && (
          <Tooltip title={copied ? '已复制' : '复制结论'}>
            <Button type="text" size="small" className="msg-action-btn" icon={copied ? <CheckOutlined /> : <CopyOutlined />} onClick={copySummary} aria-label="复制结论" />
          </Tooltip>
        )}
        {onResend && prevUserIndex !== undefined && prevUserContent && (
          <Tooltip title="基于此提问重新生成">
            <Button type="text" size="small" className="msg-action-btn" icon={<ReloadOutlined />} disabled={busy} onClick={() => onResend(prevUserIndex, prevUserContent)} aria-label="重新生成" />
          </Tooltip>
        )}
      </span>
    </div>
    <ThinkingBox steps={steps} durationMs={answer.duration_ms} thinkingEnabled={answer.thinking_enabled} />
    {answer.error && <Typography.Paragraph type="danger">{answer.error}</Typography.Paragraph>}
    {prose(answer.summary)}{prose(answer.explanation)}
    {groups.map(({ task, results }, index) => <section className="result-section" key={`${task}-${index}`}>
      {task === 'quality' && results.map((report, i) => <QualityResult key={i} report={report} />)}
      {task === 'classification' && <ClassificationResult results={results} />}
      {task === 'clustering' && <ClusteringResult results={results} />}
      {task === 'reduction' && <ReductionResult results={results} />}
      {task === 'history' && <HistoryResult results={results.flatMap((item) => item.experiments || [item])} />}
      {task === 'graph' && <GraphStatusResult results={results} />}
      {task === 'recommendation' && <RecommendationResult results={results} onInspectNode={onInspectNode} />}
      {task === 'mining' && <MiningResult results={results} onInspectNode={onInspectNode} />}
      {task === 'link' && <LinkResult results={results} onInspectNode={onInspectNode} />}
      {!['quality', 'classification', 'clustering', 'reduction', 'history', 'graph', 'recommendation', 'mining', 'link'].includes(task) && <RawDetails data={results} />}
    </section>)}
    <Evidence answer={answer} />
    {followUps.length > 0 && (
      <div className="followups">
        <span className="followups-label">继续追问：</span>
        {followUps.map((prompt) => (
          <button key={prompt} type="button" className="followup-btn" onClick={() => onPrompt?.(prompt)}>{prompt}</button>
        ))}
      </div>
    )}
  </article>;
}

export default function MessageView({ sessionId, messages, running, liveJob, busy, onPrompt, onResend, onInspectNode }: {
  sessionId?: string;
  messages: SessionMessage[];
  running?: string;
  liveJob?: (Job & { sessionId?: string }) | null;
  busy?: boolean;
  onPrompt?: (prompt: string) => void;
  onResend?: (truncateIndex: number, content: string) => void;
  onInspectNode?: (nodeId: string) => void;
}) {
  const endRef = useRef<HTMLDivElement>(null);
  const trackerRef = useRef<{ sessionId?: string; count: number }>({ sessionId, count: messages.length });

  const streamSignature = `${liveJob?.thinking_steps?.length ?? 0}:${liveJob?.thinking_steps?.map((s) => `${s.reasoning?.length ?? 0}:${s.calls?.map((c) => c.status).join(',') ?? ''}`).join('|') ?? ''}:${liveJob?.live_content?.length ?? 0}`;

  useEffect(() => {
    const prev = trackerRef.current;
    const sameSession = prev.sessionId === sessionId;
    const grew = messages.length > prev.count;
    trackerRef.current = { sessionId, count: messages.length };
    if (sameSession && grew) {
      endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
      return;
    }
    if (running) {
      const scroller = endRef.current?.closest('.conversation');
      const nearBottom = !scroller || (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 180);
      if (nearBottom) {
        endRef.current?.scrollIntoView({ behavior: 'auto', block: 'end' });
      }
    }
  }, [sessionId, messages.length, running, streamSignature]);

  if (!messages.length && !running) return <section className="welcome">
    <h2>想了解电影评分的哪一面？</h2>
    <div className="prompt-grid">
      {welcomePrompts.map((item) => (
        <button className="prompt-card" type="button" key={item.prompt} onClick={() => onPrompt?.(item.prompt)}>
          <span className="prompt-tag">{item.tag}</span>
          <span className="prompt-text">{item.prompt}</span>
        </button>
      ))}
    </div>
  </section>;

  const liveSteps = liveJob?.thinking_steps || [];
  const liveContent = liveJob?.live_content || '';

  return <div className="conversation-inner">
    {messages.map((message, index) => message.role === 'user' ? (
      <UserMessage key={`${sessionId || 'new'}-${index}-user`} message={message} index={index} busy={busy} onResend={onResend} />
    ) : (
      <AnswerCard
        key={`${sessionId || 'new'}-${index}-assistant`}
        answer={message.answer || {}}
        createdAt={message.created_at}
        prevUserIndex={index > 0 && messages[index - 1]?.role === 'user' ? index - 1 : undefined}
        prevUserContent={index > 0 && messages[index - 1]?.role === 'user' ? messages[index - 1]?.content : undefined}
        isLast={index === messages.length - 1}
        running={Boolean(running)}
        busy={busy}
        onPrompt={onPrompt}
        onResend={onResend}
        onInspectNode={onInspectNode}
      />
    ))}
    {running && (
      <article className="message assistant-message live-turn" aria-live="polite">
        <div className="message-meta">
          <span>MovieLens Agent</span>
          <Tag color="processing" icon={<Spin size="small" style={{ marginRight: 6 }} />}>生成中</Tag>
        </div>
        <ThinkingBox
          steps={liveSteps}
          live
          startedAt={liveJob?.started_at}
          stage={running}
        />
        {liveContent && (
          <div className="live-prose-wrap">
            {prose(liveContent)}
            <span className="thinking-cursor" aria-hidden="true" />
          </div>
        )}
      </article>
    )}
    <div ref={endRef} />
  </div>;
}
