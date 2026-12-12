import { useCallback, useEffect, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { App as AntApp, Button, Drawer, Input, Layout, List, Popover, Tooltip, Typography } from 'antd';
import { ApartmentOutlined, BulbOutlined, CloseOutlined, CodeOutlined, DeleteOutlined, FolderOpenOutlined, MenuUnfoldOutlined, PlusOutlined, QuestionCircleOutlined, SendOutlined } from '@ant-design/icons';
import { get, post, remove } from './api';
import { when } from './format';
import { Bootstrap, Job, Session, SessionSummary } from './types';
import GraphBrowser from './components/GraphBrowser';
import MessageView, { welcomePrompts } from './components/MessageView';
import WorkspacePanel, { WorkspaceTab } from './components/WorkspacePanel';

const { Header } = Layout;

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function readStoredNumber(key: string, fallback: number, min: number, max: number) {
  try {
    const raw = Number(localStorage.getItem(key));
    return Number.isFinite(raw) && raw > 0 ? clamp(raw, min, max) : fallback;
  } catch {
    return fallback;
  }
}

function readHashSession(): string | null {
  const match = window.location.hash.match(/^#s=([0-9a-f]{32})$/);
  return match ? match[1] : null;
}

function writeHashSession(id: string | null) {
  const nextHash = id ? `#s=${id}` : '';
  if (window.location.hash !== nextHash) {
    window.history.replaceState(null, '', window.location.pathname + window.location.search + nextHash);
  }
}

export default function App() {
  const { message, modal } = AntApp.useApp();
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [session, setSession] = useState<Session | null>(null);
  const [input, setInput] = useState('');
  const [job, setJob] = useState<(Job & { sessionId?: string }) | null>(null);
  const [busy, setBusy] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [workspaceOpen, setWorkspaceOpen] = useState(false);
  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>('versions');
  const [graphOpen, setGraphOpen] = useState(false);
  const [graphNode, setGraphNode] = useState<string | undefined>(undefined);
  const [examplesOpen, setExamplesOpen] = useState(false);
  const [thinking, setThinking] = useState<boolean>(() => {
    try { return localStorage.getItem('ml_thinking') !== '0'; } catch { return true; }
  });
  const [ptcMode, setPtcMode] = useState<boolean>(() => {
    try { return localStorage.getItem('ml_ptc_mode') === '1'; } catch { return false; }
  });
  const [siderWidth, setSiderWidth] = useState(() => readStoredNumber('ml_sider_w', 236, 180, 420));
  const [workspaceWidth, setWorkspaceWidth] = useState(() => readStoredNumber('ml_ws_w', 370, 300, 600));

  const shellRef = useRef<HTMLDivElement>(null);
  const convRef = useRef<HTMLDivElement>(null);
  const scrollMapRef = useRef<Record<string, number>>({});
  const activeSessionRef = useRef<string | undefined>(undefined);
  const streamRef = useRef<EventSource | null>(null);
  activeSessionRef.current = session?.id;

  const openWorkspace = useCallback((tab?: WorkspaceTab) => {
    if (tab) setWorkspaceTab(tab);
    setWorkspaceOpen(true);
  }, []);

  const openGraph = useCallback((target?: string) => {
    setGraphNode(target);
    setGraphOpen(true);
  }, []);

  const toggleThinking = () => {
    setThinking((prev) => {
      const next = !prev;
      try { localStorage.setItem('ml_thinking', next ? '1' : '0'); } catch { /* ignore */ }
      return next;
    });
  };

  const togglePtcMode = () => {
    setPtcMode((prev) => {
      const next = !prev;
      try { localStorage.setItem('ml_ptc_mode', next ? '1' : '0'); } catch { /* ignore */ }
      return next;
    });
  };

  const refreshBootstrap = useCallback(async () => {
    const data = await get<Bootstrap>('/api/bootstrap');
    setBootstrap(data);
    setSessions(data.sessions || []);
    return data;
  }, []);

  const openSession = useCallback(async (id: string) => {
    try {
      const loaded = await get<Session>(`/api/sessions/${id}`);
      setSession(loaded);
      writeHashSession(id);
      setHistoryOpen(false);
    } catch (error) {
      message.error(error instanceof Error ? error.message : '会话加载失败。');
    }
  }, [message]);

  useEffect(() => {
    refreshBootstrap()
      .then((data) => {
        const hashId = readHashSession();
        if (hashId && data.sessions?.some((item) => item.id === hashId)) {
          openSession(hashId);
        }
      })
      .catch((error) => message.error(error instanceof Error ? error.message : '服务连接失败。'));
  }, [refreshBootstrap, openSession, message]);

  useEffect(() => {
    const el = convRef.current;
    if (!el) return;
    const saved = session?.id ? (scrollMapRef.current[session.id] ?? 0) : 0;
    const raf = requestAnimationFrame(() => {
      el.scrollTop = saved;
    });
    return () => cancelAnimationFrame(raf);
  }, [session?.id]);

  const handleConvScroll = () => {
    if (convRef.current && session?.id) {
      scrollMapRef.current[session.id] = convRef.current.scrollTop;
    }
  };

  const startResize = (side: 'left' | 'right', event: React.MouseEvent) => {
    event.preventDefault();
    const startX = event.clientX;
    const initial = side === 'left' ? siderWidth : workspaceWidth;
    const min = side === 'left' ? 180 : 300;
    const max = side === 'left' ? 420 : 600;
    const cssVar = side === 'left' ? '--sider-w' : '--ws-w';
    let latest = initial;
    let raf = 0;

    document.body.style.userSelect = 'none';
    document.body.style.cursor = 'col-resize';
    shellRef.current?.classList.add('is-resizing');

    const applyWidth = () => {
      raf = 0;
      shellRef.current?.style.setProperty(cssVar, `${latest}px`);
    };

    const onMove = (moveEvent: MouseEvent) => {
      const delta = moveEvent.clientX - startX;
      latest = side === 'left' ? clamp(initial + delta, min, max) : clamp(initial - delta, min, max);
      if (!raf) raf = window.requestAnimationFrame(applyWidth);
    };
    const onUp = () => {
      if (raf) window.cancelAnimationFrame(raf);
      shellRef.current?.style.setProperty(cssVar, `${latest}px`);
      shellRef.current?.classList.remove('is-resizing');
      document.body.style.userSelect = '';
      document.body.style.cursor = '';
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      if (side === 'left') {
        setSiderWidth(latest);
        try { localStorage.setItem('ml_sider_w', String(latest)); } catch { /* ignore */ }
      } else {
        setWorkspaceWidth(latest);
        try { localStorage.setItem('ml_ws_w', String(latest)); } catch { /* ignore */ }
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const finishJob = useCallback(async (current: Job, sessionId: string) => {
    setJob(null);
    if (current.state === 'failed') message.error(current.error || '分析任务失败。');
    await refreshBootstrap();
    if (activeSessionRef.current === sessionId) {
      await openSession(sessionId);
    } else if (current.state === 'completed') {
      message.info('之前发起的对话分析已完成，可在左侧历史对话查看。');
    }
  }, [message, refreshBootstrap, openSession]);

  const pollJob = useCallback(async (jobId: string, sessionId: string) => {
    let current: Job = { state: 'running' };
    do {
      await new Promise((resolve) => setTimeout(resolve, 650));
      current = await get<Job>(`/api/jobs/${jobId}`);
      setJob({ ...current, sessionId });
    } while (current.state === 'running');
    await finishJob(current, sessionId);
  }, [finishJob]);

  const watchJob = useCallback((jobId: string, sessionId: string) => {
    streamRef.current?.close();
    if (typeof EventSource === 'undefined') {
      return pollJob(jobId, sessionId);
    }
    return new Promise<void>((resolve, reject) => {
      const source = new EventSource(`/api/jobs/${jobId}/stream`);
      streamRef.current = source;
      let done = false;
      source.addEventListener('state', (evt) => {
        try {
          const current = JSON.parse((evt as MessageEvent).data) as Job;
          setJob({ ...current, sessionId });
          if (current.state !== 'running') {
            done = true;
            source.close();
            if (streamRef.current === source) streamRef.current = null;
            finishJob(current, sessionId).then(resolve, reject);
          }
        } catch {
          // Ignore malformed chunk.
        }
      });
      source.onerror = () => {
        if (done) return;
        source.close();
        if (streamRef.current === source) streamRef.current = null;
        pollJob(jobId, sessionId).then(resolve, reject);
      };
    });
  }, [finishJob, pollJob]);

  useEffect(() => () => {
    streamRef.current?.close();
  }, []);

  const sendPrompt = async (raw?: string) => {
    const content = (raw ?? input).trim();
    if (!content || busy || job) return;
    setBusy(true);
    setExamplesOpen(false);
    try {
      let active = session;
      if (!active) {
        active = await post<Session>('/api/sessions', {});
        setSession(active);
        writeHashSession(active.id);
      }
      const result = await post<{ job_id: string }>(`/api/sessions/${active.id}/messages`, {
        content,
        thinking,
        mode: ptcMode ? 'ptc' : 'standard',
      });
      if (raw === undefined) setInput('');
      await openSession(active.id);
      await refreshBootstrap();
      setJob({ state: 'running', stage: '正在调用 Agent 与分析工具', sessionId: active.id, started_at: Date.now() / 1000, thinking_steps: [], live_content: '' });
      await watchJob(result.job_id, active.id);
    } catch (error) {
      message.error(error instanceof Error ? error.message : '分析请求失败。');
    } finally {
      setBusy(false);
    }
  };

  const resendFromIndex = async (truncateIndex: number, content: string) => {
    if (!session || busy || job) return;
    setBusy(true);
    try {
      const result = await post<{ job_id: string }>(`/api/sessions/${session.id}/messages`, {
        content,
        thinking,
        mode: ptcMode ? 'ptc' : 'standard',
        truncate_index: truncateIndex,
      });
      await openSession(session.id);
      await refreshBootstrap();
      setJob({ state: 'running', stage: '正在重新生成回答', sessionId: session.id, started_at: Date.now() / 1000, thinking_steps: [], live_content: '' });
      await watchJob(result.job_id, session.id);
    } catch (error) {
      message.error(error instanceof Error ? error.message : '重新提问失败。');
    } finally {
      setBusy(false);
    }
  };

  const newSession = () => {
    setSession(null);
    setInput('');
    setHistoryOpen(false);
    writeHashSession(null);
  };

  const deleteSession = (item: SessionSummary) => {
    modal.confirm({
      title: `删除“${item.title || '新对话'}”？`,
      content: '这段对话的消息和分析结果将被删除，无法恢复。',
      okText: '删除',
      okButtonProps: { danger: true },
      cancelText: '取消',
      onOk: async () => {
        try {
          await remove(`/api/sessions/${item.id}`);
          delete scrollMapRef.current[item.id];
          if (session?.id === item.id) {
            setSession(null);
            writeHashSession(null);
          }
          await refreshBootstrap();
          message.success('对话已删除。');
        } catch (error) {
          message.error(error instanceof Error ? error.message : '无法删除会话。');
        }
      },
    });
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      sendPrompt();
    }
  };

  const renderSessionList = (items: SessionSummary[]) => (
    <List
      className="session-list"
      size="small"
      dataSource={items}
      locale={{ emptyText: '新建对话后会保存在这里。' }}
      renderItem={(item) => {
        const label = item.title || '新对话';
        return (
          <List.Item
            className={item.id === session?.id ? 'session-item active' : 'session-item'}
            actions={[
              <Tooltip title="删除对话" key="delete">
                <Button
                  type="text"
                  danger
                  icon={<DeleteOutlined />}
                  aria-label={`删除对话：${label}`}
                  onClick={(event) => {
                    event.stopPropagation();
                    deleteSession(item);
                  }}
                />
              </Tooltip>,
            ]}
            onClick={() => openSession(item.id)}
          >
            <List.Item.Meta
              title={<span title={label}>{label}</span>}
              description={<span className="session-sub">{when(item.created_at)} · {item.message_count ?? 0} 条</span>}
            />
          </List.Item>
        );
      }}
    />
  );

  const title = session?.title || '新对话';
  const liveJobHere = job && (!job.sessionId || job.sessionId === session?.id) ? job : null;
  const runningHere = liveJobHere
    ? (liveJobHere.stage?.startsWith('正在执行 ') ? `正在执行 ${liveJobHere.stage.slice(5)}…` : liveJobHere.stage || '正在分析…')
    : undefined;

  const expChipLabel = bootstrap?.experiment
    ? `实验 ${when(bootstrap.experiment.created_at).slice(0, 11)} · ${bootstrap.experiment.components}维${bootstrap.experiment.clusters?.kmeans ?? '?'}群`
    : '未选实验';
  const graphAligned = Boolean(bootstrap?.graph?.available && bootstrap?.graph?.ready);
  const graphChipLabel = !bootstrap?.graph?.available
    ? '待建图谱'
    : bootstrap?.graph?.validation?.ok === false
      ? '图谱校验失败'
      : graphAligned
        ? '图谱已对齐'
        : '图谱需重建';

  const examplesContent = (
    <div className="examples-popover">
      {welcomePrompts.map((item) => (
        <button key={item.prompt} type="button" className="example-pop-item" onClick={() => sendPrompt(item.prompt)}>
          <span className="prompt-tag">{item.tag}</span>
          <span>{item.prompt}</span>
        </button>
      ))}
    </div>
  );

  const shellStyle = {
    '--sider-w': `${siderWidth}px`,
    '--ws-w': `${workspaceWidth}px`,
  } as CSSProperties;

  return <div ref={shellRef} className={`app-shell${workspaceOpen ? ' workspace-open' : ''}`} style={shellStyle}>
    <aside className="history-sider" aria-label="历史对话">
      <div className="brand"><span className="brand-mark">M</span><span>MovieLens Agent</span></div>
      <Button block icon={<PlusOutlined />} onClick={newSession} className="new-session">新建对话</Button>
      <Typography.Text type="secondary" className="section-label">历史对话</Typography.Text>
      {renderSessionList(sessions)}
    </aside>
    <div className="resizer resizer-left" role="separator" aria-orientation="vertical" title="拖动调整左侧栏宽度" onMouseDown={(e) => startResize('left', e)} />
    <Layout className="main-layout">
      <Header className="topbar">
        <Button className="mobile-button" type="text" icon={<MenuUnfoldOutlined />} onClick={() => setHistoryOpen(true)} aria-label="打开历史对话" />
        <Typography.Title level={5} ellipsis={{ tooltip: title }}>{title}</Typography.Title>
        {bootstrap && (
          <div className="topbar-context">
            <Tooltip title="查看知识图谱状态与对齐情况">
              <button type="button" className={`context-chip${graphAligned ? ' ok' : ' warn'}`} onClick={() => openWorkspace('graph')}>
                <span className="context-dot" />
                <span>{graphChipLabel}</span>
              </button>
            </Tooltip>
            <Tooltip title="切换清洗数据、实验版本或启动训练">
              <button type="button" className="context-chip" onClick={() => openWorkspace('versions')}>
                <span>{expChipLabel}</span>
              </button>
            </Tooltip>
          </div>
        )}
        {bootstrap?.graph?.available && bootstrap?.graph?.validation?.ok !== false && (
          <Button type="default" icon={<ApartmentOutlined />} onClick={() => openGraph()} className="analysis-button">浏览图谱</Button>
        )}
        <Button className="analysis-button" type="default" icon={<FolderOpenOutlined />} onClick={() => setWorkspaceOpen((value) => !value)} aria-expanded={workspaceOpen}>分析资料</Button>
      </Header>
      {bootstrap && (bootstrap.version_errors?.length || !bootstrap.deepseek_configured || !bootstrap.graph?.available || !bootstrap.graph?.ready) ? (
        <div className="setup-notice">
          {[
            ...(bootstrap.version_errors || []),
            !bootstrap.deepseek_configured ? '请配置 DeepSeek API 后再开始分析。' : '',
            !bootstrap.graph?.available ? '知识图谱尚未构建，推荐、图挖掘与链接分析需先构建图谱。' : '',
            bootstrap.graph?.available && bootstrap.graph?.validation?.ok === false ? '当前知识图谱校验未通过，推荐、图挖掘与链接分析已阻止运行。' : '',
            bootstrap.graph?.available && !bootstrap.graph?.matches_selection ? '当前知识图谱与所选清洗数据/实验不一致，请切换或重建图谱。' : '',
          ].filter(Boolean).join(' ')}
          {(!bootstrap.graph?.available || !bootstrap.graph?.ready) && (
            <button type="button" className="notice-link" onClick={() => openWorkspace('graph')}>打开分析资料</button>
          )}
        </div>
      ) : null}
      <div className="conversation" ref={convRef} onScroll={handleConvScroll} aria-busy={Boolean(runningHere)}>
        <MessageView
          sessionId={session?.id}
          messages={session?.messages || []}
          running={runningHere}
          liveJob={liveJobHere}
          busy={Boolean(job) || busy}
          onPrompt={sendPrompt}
          onResend={resendFromIndex}
          onInspectNode={openGraph}
        />
      </div>
      <div className="composer-wrap"><div className="composer">
        <Input.TextArea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={handleKeyDown} placeholder="输入你的分析问题…" autoSize={{ minRows: 1, maxRows: 5 }} maxLength={4000} disabled={Boolean(job) || busy} />
        <div className="composer-footer">
          <div className="composer-tools">
            <button type="button" className={`composer-pill${thinking ? ' active' : ''}`} onClick={toggleThinking} title="开启后展示 DeepSeek 思维链推理过程">
              <BulbOutlined /><span>深度思考{thinking ? ' · 开' : ' · 关'}</span>
            </button>
            <button type="button" className={`composer-pill${ptcMode ? ' active' : ''}`} onClick={togglePtcMode} title="切换标准工具调用与 PTC 程序化工具调用模式">
              <CodeOutlined /><span>{ptcMode ? 'PTC 模式' : '标准模式'}</span>
            </button>
            <Popover open={examplesOpen} onOpenChange={setExamplesOpen} trigger="click" placement="topLeft" content={examplesContent} title="选择示例问题">
              <button type="button" className="composer-pill"><QuestionCircleOutlined /><span>示例</span></button>
            </Popover>
          </div>
          <Button type="primary" shape="circle" aria-label="发送" title="发送" icon={<SendOutlined />} onClick={() => sendPrompt()} loading={busy} disabled={!input.trim() || Boolean(job)} />
        </div>
      </div></div>
    </Layout>
    {workspaceOpen && <div className="workspace-backdrop" onClick={() => setWorkspaceOpen(false)} aria-hidden="true" />}
    {workspaceOpen && <div className="resizer resizer-right" role="separator" aria-orientation="vertical" title="拖动调整右侧栏宽度" onMouseDown={(e) => startResize('right', e)} />}
    <aside className="workspace-aside" aria-label="分析资料">
      <div className="workspace-header">
        <Typography.Title level={5}>分析资料</Typography.Title>
        <Button type="text" size="small" icon={<CloseOutlined />} onClick={() => setWorkspaceOpen(false)} aria-label="关闭分析资料" />
      </div>
      <WorkspacePanel
        data={bootstrap}
        activeTab={workspaceTab}
        onTabChange={setWorkspaceTab}
        onRefresh={refreshBootstrap}
        onOpenGraph={openGraph}
        disabled={Boolean(job) || busy}
      />
    </aside>
    <GraphBrowser open={graphOpen} initialNode={graphNode} graphId={bootstrap?.graph?.graph_id} onClose={() => setGraphOpen(false)} />
    <Drawer title="历史对话" placement="left" open={historyOpen} onClose={() => setHistoryOpen(false)} width={300}>{renderSessionList(sessions)}</Drawer>
  </div>;
}
