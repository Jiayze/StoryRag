import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowUp,
  BookOpen,
  BookPlus,
  Bookmark,
  Check,
  ChevronDown,
  ChevronRight,
  Download,
  ExternalLink,
  Feather,
  LibraryBig,
  LoaderCircle,
  Menu,
  MessageCircle,
  PanelLeft,
  Plus,
  Power,
  Settings2,
  ShieldCheck,
  Square,
  X,
} from 'lucide-react'
import {
  active,
  api,
  download,
  scopeLabel,
  signIn,
  whole,
  draftKey,
  lastJobKey,
  RequestError,
  type Catalog,
  type Job,
  type Pin,
  type Preferences,
  type Scope,
  type Session,
  type Turn,
} from './api'
import { Answer, Cover, Source } from './Reader'
import { Manage, type Panel } from './Manage'
import './styles.css'

const getError = (e: unknown) => (e instanceof Error ? e.message : '操作失败，请稍后重试。')

function App() {
  const [catalog, setCatalog] = useState<Catalog>()
  const [settings, setSettings] = useState<Preferences>()
  const [scope, setScope] = useState<Scope | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [current, setCurrent] = useState('')
  const [focus, setFocus] = useState('')
  const [draft, setDraft] = useState(sessionStorage.getItem(draftKey) || '')
  const [pins, setPins] = useState<Pin[]>([])
  const [job, setJob] = useState<Job | null>(null)
  const [panel, open] = useState<Panel | null>(null)
  const [collapsed, setCollapsed] = useState(false)
  const [drawer, setDrawer] = useState(false)
  const [mobileSource, setMobileSource] = useState(false)
  const [notice, notify] = useState('')
  const [error, setError] = useState('')
  const [fatal, setFatal] = useState('')
  const [closed, setClosed] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const pending = useRef(false)
  const lastRequest = useRef({ signature: '', id: '' })
  const composer = useRef<HTMLTextAreaElement>(null)
  const scroll = useRef<HTMLDivElement>(null)
  const busy = active(job) || submitting
  const book = catalog?.books.find((b) => b.name === scope?.book)
  const turn = turns.find((t) => t.id === current)
  const hasLibrary = !!catalog?.books.length
  const isWorking = job?.kind === 'question' && active(job)

  function showTurn(item?: Turn) {
    setCurrent(item?.id || '')
    setFocus(item?.citations[0]?.evidence_id || item?.evidence[0]?.id || '')
    setMobileSource(false)
    setDrawer(false)
    scroll.current?.scrollTo(0, 0)
  }

  function start(next: Job) {
    setError('')
    setJob(next)
    if (next.kind === 'question') {
      showTurn()
      if (next.question) setDraft(next.question)
    }
  }

  async function refresh(initial = false) {
    const [data, preferences] = await Promise.all([api<Catalog>('library'), api<Preferences>('settings')])
    const state = await api<Session>('session')
    const selected =
      state.scope || (data.books[0] ? await api<Scope>('scope', 'PUT', whole(data.books[0].name)) : null)
    if (catalog && catalog.version !== data.version) setPins([])
    setScope(selected)
    setCatalog(data)
    setSettings(preferences)
    setTurns(state.turns)
    showTurn(state.turns.at(-1))
    if (initial && state.current) {
      if (active(state.current)) start(state.current)
      else if (state.current.status === 'failed' || state.current.status === 'cancelled') {
        setError(
          state.current.error ||
            (state.current.question ? '上次请求已取消，草稿已保留。' : '上次操作已取消。'),
        )
        if (state.current.question) setDraft(sessionStorage.getItem(draftKey) || state.current.question)
      } else if (
        state.current.kind === 'export' ||
        (state.current.kind === 'import' && state.current.id !== sessionStorage.getItem(lastJobKey))
      )
        setJob(state.current)
      else if (state.current.kind === 'question' && state.current.id !== sessionStorage.getItem(lastJobKey)) {
        sessionStorage.setItem(lastJobKey, state.current.id)
        setDraft('')
      }
    }
  }

  async function choose(next: Scope, force = false) {
    if (!force && JSON.stringify(next) === JSON.stringify(scope)) return
    const selected = await api<Scope>('scope', 'PUT', next)
    setScope(selected)
    setTurns([])
    setPins([])
    setJob(null)
    setDraft('')
    setError('')
    showTurn()
  }

  async function clear() {
    await api('history', 'DELETE')
    setTurns([])
    setJob(null)
    setPins([])
    showTurn()
    setError('')
    sessionStorage.removeItem(lastJobKey)
  }

  useEffect(() => {
    signIn()
      .then(() => refresh(true))
      .catch((e) => setFatal(getError(e)))
  }, [])
  useEffect(() => {
    if (draft && !closed) sessionStorage.setItem(draftKey, draft)
    else sessionStorage.removeItem(draftKey)
    if (composer.current) {
      composer.current.style.height = 'auto'
      composer.current.style.height = Math.min(composer.current.scrollHeight, 144) + 'px'
    }
  }, [draft, closed, !!catalog])
  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => notify(''), 3400)
    return () => clearTimeout(timer)
  }, [notice])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !panel) {
        setDrawer(false)
        setMobileSource(false)
      }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [panel])
  useEffect(() => {
    if (!job || (!active(job) && job.id === sessionStorage.getItem(lastJobKey))) return
    let ignore = false
    let timer: number
    const poll = async () => {
      try {
        const next = await api<Job>('jobs/' + job.id)
        if (ignore) return
        setError('')
        if (active(next)) {
          setJob(next)
          timer = window.setTimeout(poll, 480)
          return
        }
        if (next.status === 'succeeded') {
          if (next.kind === 'question') {
            const state = await api<Session>('session')
            if (ignore) return
            setTurns(state.turns)
            showTurn(state.turns.at(-1))
            setDraft('')
            setPins([])
          } else if (next.kind === 'import') {
            await refresh()
            if (ignore) return
            const first = next.result?.books?.[0]
            if (first) await choose(whole(first), true)
            setPins([])
            notify('导入完成，书架已更新')
          } else notify('建库包已就绪，可下载到本机')
        } else {
          setError(next.error || (next.kind === 'question' ? '提问已停止，草稿已保留。' : '操作已取消。'))
        }
        if (ignore) return
        lastRequest.current = { signature: '', id: '' }
        sessionStorage.setItem(lastJobKey, next.id)
        setJob(next)
      } catch (e) {
        if (ignore) return
        setError(getError(e))
        if (e instanceof RequestError && [401, 403, 404, 409].includes(e.status)) {
          lastRequest.current = { signature: '', id: '' }
          setJob(null)
          if (e.status === 404 || e.status === 409) {
            await refresh().catch((err) => setError(getError(err)))
          }
          return
        }
        timer = window.setTimeout(poll, 2000)
      }
    }
    void poll()
    return () => {
      ignore = true
      clearTimeout(timer)
    }
  }, [job?.id])

  async function submit() {
    if (busy || pending.current || !draft.trim() || !catalog || !scope) return
    pending.current = true
    setSubmitting(true)
    setError('')
    const body = {
      question: draft,
      scope,
      version: catalog.version,
      pins: pins.map(({ answer_id, evidence_id }) => ({ answer_id, evidence_id })),
    }
    const signature = JSON.stringify(body)
    if (lastRequest.current.signature !== signature)
      lastRequest.current = { signature, id: crypto.randomUUID() }
    try {
      start(await api<Job>('questions', 'POST', { ...body, request_id: lastRequest.current.id }))
    } catch (e) {
      setError(getError(e))
      if (e instanceof RequestError && e.status === 409)
        await refresh(true).catch((err) => setError(getError(err)))
    } finally {
      setSubmitting(false)
      pending.current = false
    }
  }
  function pick(id: string) {
    setFocus(id)
    setMobileSource(true)
  }
  function toggle(pin: Pin) {
    const next = pins.filter((p) => p.answer_id !== pin.answer_id || p.evidence_id !== pin.evidence_id)
    if (next.length < pins.length) setPins(next)
    else if (pins.length < 6) {
      setPins([...pins, pin])
      notify('已固定到下一问')
    } else notify('最多固定 6 个片段')
    setMobileSource(false)
  }
  function manage(name: Panel) {
    setDrawer(false)
    open(name)
  }
  async function quit() {
    await api('shutdown', 'POST')
    sessionStorage.removeItem('storyrag.session')
    sessionStorage.removeItem(lastJobKey)
    setClosed(true)
    open(null)
  }
  async function another() {
    const tab = window.open('about:blank', '_blank')
    if (!tab) {
      notify('请允许此页面打开新窗口')
      return
    }
    tab.opener = null
    try {
      const data = await api<{ code: string }>('tabs', 'POST')
      tab.location.replace(location.origin + '/#code=' + data.code)
    } catch (e) {
      tab.close()
      notify(getError(e))
    }
  }

  if (closed || fatal || !catalog || !settings)
    return (
      <main className="splash">
        <img src="/mark.svg" alt="" />
        <h1>StoryRag</h1>
        <p>{closed ? '服务已退出，可以关闭本页。' : fatal || '正在载入书架…'}</p>
        {fatal && (
          <button className="outline" onClick={() => location.reload()}>
            重新连接
          </button>
        )}
      </main>
    )
  const progress = job && active(job) && (
    <div className="working" role="status">
      <LoaderCircle className="spin" size={17} />
      <span>
        {job.phase}
        {job.percent !== null ? ' · ' + job.percent + '%' : ''}
      </span>
      <button
        className="quiet"
        disabled={job.status === 'cancelling'}
        onClick={() => {
          api<Job>('jobs/' + job.id + '/cancel', 'POST')
            .then(setJob)
            .catch((e) => setError(getError(e)))
        }}
      >
        <Square size={13} />
        停止
      </button>
    </div>
  )

  return (
    <div className={'application' + (collapsed ? ' collapsed' : '')}>
      <header className="topbar">
        <button className="icon mobile-menu" aria-label="打开书架" onClick={() => setDrawer(true)}>
          <Menu />
        </button>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          StoryRag
        </div>
        <nav>
          <span className="nav-active" aria-current="page">
            <Feather size={17} />
            阅读问答
          </span>
          <button onClick={() => manage('books')} disabled={busy}>
            <LibraryBig size={17} />
            我的书架
          </button>
        </nav>
        <div className="top-actions">
          <span className="local">
            <i />
            本机服务
          </span>
          <button className="icon newtab" aria-label="新建独立会话" title="新建独立会话" onClick={another}>
            <ExternalLink />
          </button>
          <button
            className="icon"
            aria-label="问答设置"
            title="问答设置"
            disabled={busy}
            onClick={() => manage('settings')}
          >
            <Settings2 />
          </button>
          <button
            className="icon"
            aria-label="退出本机服务"
            title="退出本机服务"
            disabled={busy}
            onClick={() => manage('quit')}
          >
            <Power />
          </button>
        </div>
      </header>
      <div className="workspace">
        {drawer && <button className="scrim" onClick={() => setDrawer(false)} aria-label="收起书架" />}
        <aside className={'sidebar' + (drawer ? ' opened' : '')}>
          <div className="side-head">
            <h2>当前阅读</h2>
            <button
              className="icon"
              title="导入书籍"
              disabled={busy}
              aria-label="导入书籍"
              onClick={() => manage('import')}
            >
              <Plus />
            </button>
          </div>
          {book && scope ? (
            <>
              <button
                className="book-switch"
                disabled={busy}
                onClick={() => manage('books')}
                aria-label="切换书籍"
              >
                <Cover title={book.name} />
                <div className="book-name">
                  {book.name}
                  <ChevronDown size={16} />
                </div>
                <small>
                  {book.volumes.length ? book.volumes.length + ' 卷' : book.documents + ' 份文档'} ·{' '}
                  {book.chapters} 章
                </small>
              </button>
              <button className="range" disabled={busy} onClick={() => manage('range')}>
                <ShieldCheck size={19} />
                <span>
                  阅读范围<strong>{scopeLabel(scope, book)}</strong>
                </span>
                <ChevronRight size={16} />
              </button>
            </>
          ) : (
            <button disabled={busy} className="add-book" onClick={() => manage('import')}>
              <BookPlus />
              添加第一本书
            </button>
          )}
          <div className="side-head recent">
            <h2>最近提问</h2>
            {!!turns.length && (
              <button className="quiet" disabled={busy} onClick={() => manage('clear')}>
                清空
              </button>
            )}
          </div>
          <div className="history">
            {!turns.length && <small>本页提问会保留到会话结束</small>}
            {[...turns].reverse().map((t) => (
              <button
                key={t.id}
                onClick={() => showTurn(t)}
                disabled={busy}
                className={current === t.id ? 'picked' : ''}
              >
                <MessageCircle size={15} />
                <span>{t.question}</span>
              </button>
            ))}
          </div>
          <button disabled={busy} className="manage" onClick={() => manage('books')}>
            <LibraryBig size={17} />
            书库管理
            <span>{catalog.books.length} 本</span>
            <ChevronRight size={15} />
          </button>
        </aside>
        <main className="chat">
          <div className="chat-head">
            <button
              className="icon collapse"
              aria-label="切换侧栏"
              title="切换侧栏"
              onClick={() => setCollapsed(!collapsed)}
            >
              <PanelLeft />
            </button>
            <span>{book?.name || '阅读问答'}</span>
            {book && scope && (
              <button className="mini-range" disabled={busy} onClick={() => manage('range')}>
                {scopeLabel(scope, book)}
                <ChevronDown size={13} />
              </button>
            )}
            {turn && turn.evidence.length > 0 && (
              <button className="quiet source-button" onClick={() => setMobileSource(true)}>
                <BookOpen size={17} />
                原文
              </button>
            )}
          </div>
          <div className="chat-scroll" ref={scroll}>
            {isWorking ? (
              <article className="turn">
                <div className="question">
                  <span>我的提问</span>
                  <h1>{job?.question}</h1>
                </div>
                <div className="answer-heading">
                  <Feather size={19} />
                  StoryRag
                </div>
                <div className="loading-lines">
                  <i />
                  <i />
                  <i />
                </div>
              </article>
            ) : turn ? (
              <Answer turn={turn} focus={focus} pick={pick} />
            ) : (
              <div className="welcome">
                <div className="welcome-symbol">
                  <BookOpen size={33} />
                  <Feather size={30} />
                </div>
                <h1>
                  {book
                    ? '想核对书里的哪段情节？'
                    : catalog.unavailable.length
                      ? '书库需要检查'
                      : '从一本书开始'}
                </h1>
                <p>
                  {book
                    ? '问人物、情节或前后文，回答会附上可核对的原文。'
                    : catalog.unavailable.length
                      ? '在「我的书架」查看未能通过索引核对的书籍。'
                      : '导入 TXT 小说，或载入已有的 StoryRag 建库包。'}
                </p>
                {book ? (
                  <div className="suggestions">
                    {['开篇发生了什么？', '最先出场的人是谁？', '故事从哪里开始？'].map((s) => (
                      <button
                        className="outline"
                        key={s}
                        onClick={() => {
                          setDraft(s)
                          composer.current?.focus()
                        }}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                ) : (
                  <button className="primary" disabled={busy} onClick={() => manage('import')}>
                    <BookPlus size={17} />
                    导入书籍
                  </button>
                )}
              </div>
            )}
          </div>
          <div className="compose-wrap">
            {error && (
              <div className="error" role="alert">
                {error}
                <button className="icon" onClick={() => setError('')} aria-label="关闭提示">
                  <X />
                </button>
              </div>
            )}
            {progress}
            {job?.kind === 'export' && job.status === 'succeeded' && (
              <div className="working">
                <Check size={17} />
                <span>《{job.result?.book}》已打包</span>
                <button className="quiet" onClick={() => download(job).catch((e) => setError(getError(e)))}>
                  <Download size={16} />
                  下载 ZIP
                </button>
              </div>
            )}
            {hasLibrary && (
              <>
                {!!pins.length && (
                  <div className="pins">
                    {pins.map((p) => (
                      <button key={p.answer_id + p.evidence_id} onClick={() => toggle(p)} disabled={busy}>
                        <Bookmark size={14} />
                        <span>{p.label}</span>
                        <X size={13} />
                      </button>
                    ))}
                  </div>
                )}
                <form
                  className="composer"
                  onSubmit={(e) => {
                    e.preventDefault()
                    void submit()
                  }}
                >
                  <textarea
                    rows={1}
                    maxLength={4000}
                    ref={composer}
                    aria-label="输入问题"
                    placeholder={turn ? '继续追问，或提出一个新问题…' : '输入关于这本书的问题…'}
                    value={draft}
                    readOnly={busy}
                    onChange={(e) => setDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                        e.preventDefault()
                        void submit()
                      }
                    }}
                  />
                  <button
                    className="send"
                    type="submit"
                    aria-label="发送问题"
                    disabled={!draft.trim() || busy}
                  >
                    <ArrowUp size={21} />
                  </button>
                </form>
                <div className="hint">
                  {!settings.chat_ready || !settings.embedding_ready
                    ? '请先在本机 .env 中配置模型密钥并重启服务'
                    : '回答由模型生成，请核对原文'}
                  <span>Shift + Enter 换行</span>
                </div>
              </>
            )}
          </div>
        </main>
        <Source
          key={turn?.id || 'empty'}
          turn={turn}
          focus={focus}
          pick={pick}
          pins={pins}
          toggle={toggle}
          notify={notify}
          mobile={mobileSource}
          back={() => setMobileSource(false)}
        />
      </div>
      {panel && (
        <Manage
          key={panel}
          {...{ panel, open, catalog, book, scope, choose, notify, start, clear, settings, refresh, quit }}
          saveSettings={setSettings}
        />
      )}
      {notice && (
        <div className="toast" role="status">
          {notice}
        </div>
      )}
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
