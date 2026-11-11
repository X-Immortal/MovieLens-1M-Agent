import { useCallback, useEffect, useState } from 'react';
import { App as AntApp, Button, Drawer, Input, Layout, List, Modal, Space, Tag, Tooltip, Typography } from 'antd';
import { DeleteOutlined, MenuFoldOutlined, MenuUnfoldOutlined, PlusOutlined, SettingOutlined, SendOutlined } from '@ant-design/icons';
import { api, get, post, remove } from './api';
import { Bootstrap, Job, Session, SessionSummary } from './types';
import MessageView from './components/MessageView';
import WorkspacePanel from './components/WorkspacePanel';
import { when } from './format';

const { Header, Sider, Content } = Layout;
const prompts = ['用户 1 会给电影 1 打高分吗？', '比较 K-Means 与层次聚类的用户群体。', '比较 PCA 与 SVD 的二维降维结果。', '清洗前后的数据质量有什么变化？'];

export default function App() {
  const { message, modal } = AntApp.useApp();
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [session, setSession] = useState<Session | null>(null);
  const [input, setInput] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [workspaceOpen, setWorkspaceOpen] = useState(false);

  const refreshBootstrap = useCallback(async () => {
    const data = await get<Bootstrap>('/api/bootstrap');
    setBootstrap(data);
    setSessions(data.sessions || []);
    return data;
  }, []);

  const openSession = useCallback(async (id: string) => {
    try { setSession(await get<Session>(`/api/sessions/${id}`)); setHistoryOpen(false); }
    catch (error) { message.error(error instanceof Error ? error.message : '会话加载失败。'); }
  }, [message]);

  useEffect(() => {
    refreshBootstrap().then((data) => { if (data.sessions?.length) openSession(data.sessions[0].id); }).catch((error) => message.error(error instanceof Error ? error.message : '服务连接失败。'));
  }, [refreshBootstrap, openSession, message]);

  const pollJob = useCallback(async (jobId: string, sessionId: string) => {
    let current: Job = { state: 'running' };
    do {
      await new Promise((resolve) => setTimeout(resolve, 900));
      current = await get<Job>(`/api/jobs/${jobId}`);
      setJob(current);
    } while (current.state === 'running');
    setJob(null);
    if (current.state === 'failed') message.error(current.error || '分析任务失败。');
    await refreshBootstrap();
    await openSession(sessionId);
  }, [message, refreshBootstrap, openSession]);

  const sendPrompt = async (raw?: string) => {
    const content = (raw ?? input).trim();
    if (!content || busy || job) return;
    setBusy(true);
    try {
      let active = session;
      if (!active) {
        active = await post<Session>('/api/sessions', {});
        setSession(active);
      }
      const result = await post<{ job_id: string }>(`/api/sessions/${active.id}/messages`, { content });
      setInput('');
      await openSession(active.id);
      await refreshBootstrap();
      setJob({ state: 'running', stage: '正在调用 Agent 与分析工具' });
      await pollJob(result.job_id, active.id);
    } catch (error) { message.error(error instanceof Error ? error.message : '分析请求失败。'); }
    finally { setBusy(false); }
  };

  const newSession = () => { setSession(null); setInput(''); setHistoryOpen(false); };
  const deleteSession = (item: SessionSummary) => {
    modal.confirm({ title: `删除“${item.title || '新对话'}”？`, content: '这段对话的消息和分析结果将被删除，无法恢复。', okText: '删除', okButtonProps: { danger: true }, cancelText: '取消', onOk: async () => { try { await remove(`/api/sessions/${item.id}`); if (session?.id === item.id) setSession(null); await refreshBootstrap(); message.success('对话已删除。'); } catch (error) { message.error(error instanceof Error ? error.message : '无法删除会话。'); } } });
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); sendPrompt(); } };
  const title = session?.title || '新对话';
  const runningText = job?.stage?.startsWith('正在执行 ') ? `正在执行 ${job.stage.slice(5)}…` : job?.stage || '正在分析…';

  return <Layout className="app-shell">
    <Sider className="history-sider" width={236} theme="light">
      <div className="brand"><span className="brand-mark">M</span><span>MovieLens Agent</span></div>
      <Button block icon={<PlusOutlined />} onClick={newSession} className="new-session">新建对话</Button>
      <Typography.Text type="secondary" className="section-label">历史对话</Typography.Text>
      <List className="session-list" size="small" dataSource={sessions} locale={{ emptyText: '新建对话后会保存在这里。' }} renderItem={(item) => <List.Item className={item.id === session?.id ? 'session-item active' : 'session-item'} actions={[<Tooltip title="删除对话" key="delete"><Button type="text" danger icon={<DeleteOutlined />} aria-label={`删除对话：${item.title || '新对话'}`} onClick={(event) => { event.stopPropagation(); deleteSession(item); }} /></Tooltip>]} onClick={() => openSession(item.id)}><List.Item.Meta title={item.title || '新对话'} description={`${item.message_count || 0} 条消息 · ${when(item.created_at)}`} /></List.Item>} />
    </Sider>
    <Layout className="main-layout">
      <Header className="topbar">
        <Button className="mobile-button" type="text" icon={<MenuUnfoldOutlined />} onClick={() => setHistoryOpen(true)} aria-label="打开历史对话" />
        <Typography.Title level={5} ellipsis={{ tooltip: title }}>{title}</Typography.Title>
        <Space>
          <Tag color={bootstrap?.deepseek_configured ? 'green' : 'orange'}>{bootstrap?.deepseek_configured ? 'Agent 在线' : '待配置 API'}</Tag>
          <Button type="text" icon={<SettingOutlined />} onClick={() => setWorkspaceOpen(true)}>分析资料</Button>
        </Space>
      </Header>
      {bootstrap && (bootstrap.version_errors?.length || !bootstrap.deepseek_configured) ? <div className="setup-notice">{[...(bootstrap.version_errors || []), !bootstrap.deepseek_configured ? '请配置 DeepSeek API 后再开始分析。' : ''].filter(Boolean).join(' ')}</div> : null}
      <Content className="conversation" aria-busy={Boolean(job)}><MessageView messages={session?.messages || []} running={job ? runningText : undefined} /></Content>
      <div className="composer-wrap"><div className="composer">
        <Input.TextArea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={handleKeyDown} placeholder="输入你的分析问题…" autoSize={{ minRows: 2, maxRows: 5 }} maxLength={4000} showCount disabled={Boolean(job) || busy} />
        <div className="composer-footer"><Typography.Text type="secondary">Enter 发送，Shift + Enter 换行</Typography.Text><Button type="primary" icon={<SendOutlined />} onClick={() => sendPrompt()} loading={busy} disabled={!input.trim() || Boolean(job)}>发送</Button></div>
      </div></div>
    </Layout>
    <aside className="workspace-aside"><WorkspacePanel data={bootstrap} onRefresh={refreshBootstrap} disabled={Boolean(job) || busy} /></aside>
    <Drawer title="历史对话" placement="left" open={historyOpen} onClose={() => setHistoryOpen(false)} width={300}><List size="small" dataSource={sessions} locale={{ emptyText: '新建对话后会保存在这里。' }} renderItem={(item) => <List.Item actions={[<Button type="text" danger icon={<DeleteOutlined />} key="delete" onClick={(event) => { event.stopPropagation(); deleteSession(item); }} />]} onClick={() => openSession(item.id)}><List.Item.Meta title={item.title || '新对话'} description={`${item.message_count || 0} 条消息`} /></List.Item>} /></Drawer>
    <Drawer title="分析资料" placement="right" open={workspaceOpen} onClose={() => setWorkspaceOpen(false)} width={360}><WorkspacePanel data={bootstrap} onRefresh={refreshBootstrap} disabled={Boolean(job) || busy} /></Drawer>
  </Layout>;
}
