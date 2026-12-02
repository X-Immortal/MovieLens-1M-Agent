export type SessionSummary = {
  id: string;
  title?: string;
  created_at?: string;
  message_count?: number;
};

export type SessionMessage = {
  role: 'user' | 'assistant';
  content?: string;
  answer?: Answer;
  created_at?: string;
  selection?: { clean_task_id?: string; experiment_id?: string; graph_id?: string };
};

export type Session = SessionSummary & { messages: SessionMessage[] };
export type ThinkingStep = {
  round: number;
  reasoning?: string;
  note?: string;
  calls?: { id?: string; name: string; arguments?: Record<string, any>; status: string; error?: string }[];
};
export type Answer = Record<string, any> & {
  summary?: string;
  explanation?: string;
  results?: any[];
  thinking_steps?: ThinkingStep[];
  duration_ms?: number;
  thinking_enabled?: boolean;
};
export type Job = {
  job_id?: string;
  id?: string;
  state: 'running' | 'completed' | 'failed';
  stage?: string;
  error?: string;
  log_url?: string;
  graph_id?: string;
  started_at?: number;
  thinking_steps?: ThinkingStep[];
  live_content?: string;
};
export type Bootstrap = {
  versions: { clean: any[]; experiment: any[]; graph?: any[] };
  selection: { clean_task_id?: string; experiment_id?: string; graph_id?: string };
  quality?: any;
  experiment?: any;
  model_ready?: boolean;
  graph_ready?: boolean;
  deepseek_configured?: boolean;
  version_errors?: string[];
  graph?: any;
  artifacts: any[];
  sessions: SessionSummary[];
};
