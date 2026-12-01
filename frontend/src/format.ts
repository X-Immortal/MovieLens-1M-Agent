export const algorithmNames: Record<string, string> = {
  logistic_regression: '逻辑回归',
  decision_tree: '决策树',
  kmeans: 'K-Means',
  agglomerative: '层次聚类',
  pca: 'PCA',
  truncated_svd: 'Truncated SVD',
  quality_report: '质量报告',
  hadoop_streaming: 'Hadoop 清洗',
  experiment_history: '实验记录',
  graph_status: '图谱状态',
  recommend_uu: 'User-User 协同过滤',
  recommend_ii: 'Item-Item 协同过滤',
  mine_louvain: 'Louvain 社区发现',
  mine_kmeans: '节点相似度 K-Means',
  mine_hierarchical: 'Ward 层次聚类',
  link_pagerank: 'PageRank',
  link_tspr: '主题敏感 PageRank',
  link_random_walk: '随机游走',
};

const dateFormat = new Intl.DateTimeFormat('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
const countFormat = new Intl.NumberFormat('zh-CN');

export const when = (value?: string) => value ? dateFormat.format(new Date(value)) : '导入记录';
export const count = (value: unknown) => Number.isFinite(Number(value)) ? countFormat.format(Number(value)) : '—';
export const num = (value: unknown, digits = 3) => typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—';
export const pct = (value: unknown, digits = 1) => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : '—';
export const fileSize = (bytes: unknown) => !Number.isFinite(Number(bytes)) ? '—' : Number(bytes) >= 1048576 ? `${(Number(bytes) / 1048576).toFixed(1)} MB` : `${Math.ceil(Number(bytes) / 1024)} KB`;

export function versionTime(identifier?: string) {
  const match = String(identifier || '').match(/(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/);
  return match ? when(`${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}Z`) : '历史实验';
}

export const algorithmName = (value: string) => algorithmNames[value] || value;
