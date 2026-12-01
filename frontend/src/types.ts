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
  selection?: { clean_task_id?: string; experiment_id?: string };
};

export type Session = SessionSummary & { messages: SessionMessage[] };
export type Answer = Record<string, any> & { summary?: string; explanation?: string; results?: any[] };
export type Job = { job_id?: string; id?: string; state: 'running' | 'completed' | 'failed'; stage?: string; error?: string; log_url?: string };
export type Bootstrap = {
  versions: { clean: any[]; experiment: any[] };
  selection: { clean_task_id?: string; experiment_id?: string };
  quality?: any;
  experiment?: any;
  model_ready?: boolean;
  deepseek_configured?: boolean;
  version_errors?: string[];
  graph?: any;
  artifacts: any[];
  sessions: SessionSummary[];
};
