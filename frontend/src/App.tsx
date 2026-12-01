import { useCallback, useEffect, useState } from 'react';
import { App as AntApp, Button, Drawer, Input, Layout, List, Tooltip, Typography } from 'antd';
import { ApartmentOutlined, DeleteOutlined, FolderOpenOutlined, MenuUnfoldOutlined, PlusOutlined, SendOutlined } from '@ant-design/icons';
import { api, get, post, remove } from './api';
import { Bootstrap, Job, Session, SessionSummary } from './types';
import GraphBrowser from './components/GraphBrowser';
import MessageView from './components/MessageView';
import WorkspacePanel from './components/WorkspacePanel';

const { Header, Sider, Content } = Layout;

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
  const [graphOpen, setGraphOpen] = useState(false);
  const [graphNode, setGraphNode] = useState<string | undefined>(undefined);

  const openGraph = useCallback((target?: string) => {
    setGraphNode(target);
    setGraphOpen(true);
  }, []);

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

  return <Layout className={`app-shell${workspaceOpen ? ' workspace-open' : ''}`}>
    <Sider className="history-sider" width={236} theme="light">
      <div className="brand"><span className="brand-mark">M</span><span>MovieLens Agent</span></div>
      <Button block icon={<PlusOutlined />} onClick={newSession} className="new-session">新建对话</Button>
      <Typography.Text type="secondary" className="section-label">历史对话</Typography.Text>
      <List className="session-list" size="small" dataSource={sessions} locale={{ emptyText: '新建对话后会保存在这里。' }} renderItem={(item) => { const label = item.title || '新对话'; return <List.Item className={item.id === session?.id ? 'session-item active' : 'session-item'} actions={[<Tooltip title="删除对话" key="delete"><Button type="text" danger icon={<DeleteOutlined />} aria-label={`删除对话：${label}`} onClick={(event) => { event.stopPropagation(); deleteSession(item); }} /></Tooltip>]} onClick={() => openSession(item.id)}><List.Item.Meta title={<span title={label}>{label}</span>} /></List.Item>; }} />
    </Sider>
    <Layout className="main-layout">
      <Header className="topbar">
        <Button className="mobile-button" type="text" icon={<MenuUnfoldOutlined />} onClick={() => setHistoryOpen(true)} aria-label="打开历史对话" />
        <Typography.Title level={5} ellipsis={{ tooltip: title }}>{title}</Typography.Title>
        {bootstrap?.graph?.available && (
          <Button type="default" icon={<ApartmentOutlined />} onClick={() => openGraph()} className="analysis-button">浏览图谱</Button>
        )}
        <Button className="analysis-button" type="default" icon={<FolderOpenOutlined />} onClick={() => setWorkspaceOpen((value) => !value)} aria-expanded={workspaceOpen}>分析资料</Button>
      </Header>
      {bootstrap && (bootstrap.version_errors?.length || !bootstrap.deepseek_configured || !bootstrap.graph?.available || (bootstrap.graph?.available && !bootstrap.graph?.matches_selection)) ? (
        <div className="setup-notice">
          {[
            ...(bootstrap.version_errors || []),
            !bootstrap.deepseek_configured ? '请配置 DeepSeek API 后再开始分析。' : '',
            !bootstrap.graph?.available ? '知识图谱尚未构建，推荐、图挖掘与链接分析需先构建图谱。' : '',
            bootstrap.graph?.available && !bootstrap.graph?.matches_selection ? '当前知识图谱与所选清洗数据/实验不一致，请重建图谱。' : '',
          ].filter(Boolean).join(' ')}
          {(!bootstrap.graph?.available || !bootstrap.graph?.matches_selection) && (
            <button type="button" className="notice-link" onClick={() => setWorkspaceOpen(true)}>打开分析资料</button>
          )}
        </div>
      ) : null}
      <Content className="conversation" aria-busy={Boolean(job)}><MessageView sessionId={session?.id} messages={session?.messages || []} running={job ? runningText : undefined} onPrompt={sendPrompt} onReusePrompt={(text) => setInput(text)} onInspectNode={openGraph} /></Content>
      <div className="composer-wrap"><div className="composer">
        <Input.TextArea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={handleKeyDown} placeholder="输入你的分析问题…" autoSize={{ minRows: 1, maxRows: 5 }} maxLength={4000} disabled={Boolean(job) || busy} />
        <div className="composer-footer"><span className="composer-hint">Enter 发送 · Shift+Enter 换行</span><Button type="primary" shape="circle" aria-label="发送" title="发送" icon={<SendOutlined />} onClick={() => sendPrompt()} loading={busy} disabled={!input.trim() || Boolean(job)} /></div>
      </div></div>
    </Layout>
    <aside className="workspace-aside" aria-label="分析资料"><div className="workspace-header"><Typography.Title level={5}>分析资料</Typography.Title><Button type="text" onClick={() => setWorkspaceOpen(false)}>关闭</Button></div><WorkspacePanel data={bootstrap} onRefresh={refreshBootstrap} onOpenGraph={openGraph} disabled={Boolean(job) || busy} /></aside>
    <GraphBrowser open={graphOpen} initialNode={graphNode} onClose={() => setGraphOpen(false)} />
    <Drawer title="历史对话" placement="left" open={historyOpen} onClose={() => setHistoryOpen(false)} width={300}><List size="small" dataSource={sessions} locale={{ emptyText: '新建对话后会保存在这里。' }} renderItem={(item) => { const label = item.title || '新对话'; return <List.Item actions={[<Button type="text" danger icon={<DeleteOutlined />} key="delete" onClick={(event) => { event.stopPropagation(); deleteSession(item); }} />]} onClick={() => openSession(item.id)}><List.Item.Meta title={<span title={label}>{label}</span>} /></List.Item>; }} /></Drawer>
  </Layout>;
}
