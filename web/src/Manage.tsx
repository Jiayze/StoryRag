import { useEffect, useRef, useState, type ReactNode } from 'react'
import { BookPlus, Check, Download, FileUp, Plus, Settings2, ShieldCheck, Trash2, X } from 'lucide-react'
import {
  api,
  scopeLabel,
  whole,
  type Alias,
  type Book,
  type Catalog,
  type Job,
  type Preferences,
  type Preview,
  type Scope,
} from './api'
import { Cover } from './Reader'

export type Panel = 'books' | 'range' | 'import' | 'settings' | 'aliases' | 'export' | 'clear' | 'quit'
type Props = {
  panel: Panel
  open: (panel: Panel | null) => void
  catalog: Catalog
  book?: Book
  scope?: Scope | null
  choose: (scope: Scope) => Promise<void>
  notify: (message: string) => void
  start: (job: Job) => void
  clear: () => Promise<void>
  settings: Preferences
  saveSettings: (p: Preferences) => void
  refresh: () => Promise<void>
  quit: () => Promise<void>
}

const titles = {
  books: '我的书架',
  range: '阅读范围',
  import: '导入书籍',
  settings: '问答设置',
  aliases: '人物别名',
  export: '导出建库包',
  clear: '清空当前对话',
  quit: '退出本机服务',
}

function Dialog({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    ref.current?.showModal()
  }, [])
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="modal">
        <header>
          <h2>{title}</h2>
          <button className="icon" aria-label="关闭" onClick={close}>
            <X />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  )
}

function Flow({ rows }: { rows: string[] }) {
  return (
    <div className="notice">
      <b>当前数据流向</b>
      {rows.map((row) => (
        <div key={row}>{row}</div>
      ))}
    </div>
  )
}

export function Manage({
  panel,
  open,
  catalog,
  book,
  scope,
  choose,
  notify,
  start,
  clear,
  settings,
  saveSettings,
  refresh,
  quit,
}: Props) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [limits, setLimits] = useState<Scope>(scope || whole(''))
  const [form, setForm] = useState(settings)
  const [aliases, setAliases] = useState<Alias[]>([])
  const [aliasReady, setAliasReady] = useState(false)
  const [target, setTarget] = useState('')
  const [preview, setPreview] = useState<Preview | null>(null)
  const [files, setFiles] = useState<File[]>([])
  const [overwrite, setOverwrite] = useState(false)
  const [requestId] = useState(() => crypto.randomUUID())
  const fileInput = useRef<HTMLInputElement>(null)
  const isZip = files.length === 1 && files[0].name.toLowerCase().endsWith('.zip')
  const replacing = !!(preview?.files?.updated.length || preview?.conflicts.length)
  const usable = book?.reading || []
  const through = limits.through
  const chapterCount = usable.find((v) => v.index === through?.volume_index)?.chapters || 0

  useEffect(() => {
    if (panel === 'aliases' && book) {
      api<Alias[]>('aliases?book=' + encodeURIComponent(book.name))
        .then((a) => {
          setAliases(a)
          setAliasReady(true)
        })
        .catch((e) => setError(e.message))
    }
  }, [panel, book?.name])
  const run = async (work: () => Promise<void>) => {
    if (pending) return
    setPending(true)
    setError('')
    try {
      await work()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  const close = () => {
    if (!pending) open(null)
  }
  const confirm = (label: string, work: () => Promise<void>, disabled = false) => (
    <footer>
      <button className="quiet" onClick={close} disabled={pending}>
        取消
      </button>
      <button className="primary" disabled={pending || disabled} onClick={() => run(work)}>
        {pending ? '请稍候…' : label}
      </button>
    </footer>
  )
  const invalidate = () => {
    setPreview(null)
    setOverwrite(false)
    setError('')
  }
  const selectFiles = (items: File[]) => {
    invalidate()
    if (items.reduce((n, f) => n + f.size, 0) >= 128 * 1024 * 1024) {
      setFiles([])
      setError(
        '请将单次上传控制在 128 MiB 以内。大文件请退出服务后用 build_db.py 导入，ZIP 加 --import-zip。',
      )
      return
    }
    setFiles(items)
    if (items.length === 1 && !target) setTarget(items[0].name.replace(/\.txt$/i, ''))
  }
  const showPreview = async () => {
    const data = new FormData()
    data.append('book', target.trim())
    files.forEach((file) => data.append('files', file))
    setPreview(await api<Preview>('imports/preview', 'POST', data))
  }
  const submit = async () => {
    if (!preview) return
    const job = await api<Job>('imports', 'POST', {
      request_id: requestId,
      version: preview.version,
      preview_id: preview.id,
      overwrite,
    })
    start(job)
    open(null)
  }
  const setAlias = (i: number, key: keyof Alias, value: string) =>
    setAliases(aliases.map((a, k) => (i === k ? { ...a, [key]: value } : a)))
  return (
    <Dialog title={titles[panel]} close={close}>
      {panel === 'books' && (
        <>
          <div className="intro">
            已入库 {catalog.indexed} 份文档 · 目录中有 {catalog.discovered} 份 TXT ·{' '}
            {catalog.vectors.toLocaleString()} 个向量
          </div>
          {!!catalog.unavailable.length && (
            <div className="notice" role="alert">
              <b>以下书籍的索引不完整，暂时无法检索</b>
              {catalog.unavailable.join('、')}。请先核对原文和备份，再退出服务并运行 python build_db.py
              --corpus "书名" --rebuild。
            </div>
          )}
          <div className="book-list">
            {catalog.books.map((b) => (
              <button
                key={b.name}
                onClick={() =>
                  run(async () => {
                    if (b.name !== book?.name) await choose(whole(b.name))
                    open(null)
                  })
                }
              >
                <Cover title={b.name} small />
                <span>
                  <b>{b.name}</b>
                  <small>
                    {b.documents} 份文档 · {b.chapters} 章
                  </small>
                </span>
                {book?.name === b.name && <Check size={20} />}
              </button>
            ))}
          </div>
          <button className="outline full" onClick={() => open('import')}>
            <BookPlus size={17} />
            导入书籍
          </button>
          {book && (
            <div className="manage-row">
              <button
                className="quiet"
                disabled={!!scope?.through}
                title={scope?.through ? '按章阅读时隐藏全书别名' : undefined}
                onClick={() => open('aliases')}
              >
                管理人物别名
              </button>
              <button className="quiet" onClick={() => open('export')}>
                <Download size={16} />
                导出本书
              </button>
            </div>
          )}
        </>
      )}
      {panel === 'range' && book && (
        <>
          <p className="intro">当前范围 · {scope ? scopeLabel(scope, book) : book.name}</p>
          <div className="choices">
            <button
              className={!through && !limits.volumes.length ? 'chosen' : ''}
              onClick={() => setLimits(whole(book.name))}
            >
              全书
            </button>
            <button
              className={!through && limits.volumes.length ? 'chosen' : ''}
              disabled={!book.volumes.length}
              onClick={() => setLimits({ ...whole(book.name), volumes: [book.volumes[0].index] })}
            >
              指定分卷
            </button>
            <button
              className={through ? 'chosen' : ''}
              disabled={!usable.length}
              onClick={() =>
                setLimits({
                  ...whole(book.name),
                  through: { volume_index: usable[0].index, chapter_index: 0 },
                })
              }
            >
              读到某章
            </button>
          </div>
          {!through && limits.volumes.length > 0 && (
            <div className="volume-list">
              {book.volumes.map((v) => (
                <label className="check" key={v.index}>
                  <input
                    type="checkbox"
                    checked={limits.volumes.includes(v.index)}
                    disabled={limits.volumes.length === 1 && limits.volumes.includes(v.index)}
                    onChange={(e) =>
                      setLimits({
                        ...limits,
                        volumes: e.currentTarget.checked
                          ? [...limits.volumes, v.index]
                          : limits.volumes.filter((n) => n !== v.index),
                      })
                    }
                  />
                  {v.label}
                  <small>{v.chunks} 个片段</small>
                </label>
              ))}
            </div>
          )}
          {through && (
            <>
              <div className="two-fields">
                <label>
                  当前卷
                  <select
                    value={through.volume_index}
                    onChange={(e) =>
                      setLimits({
                        ...limits,
                        through: { volume_index: Number(e.target.value), chapter_index: 0 },
                      })
                    }
                  >
                    {usable.map((v) => (
                      <option value={v.index} key={v.index}>
                        {v.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  已读至
                  <select
                    value={through.chapter_index}
                    onChange={(e) =>
                      setLimits({ ...limits, through: { ...through, chapter_index: Number(e.target.value) } })
                    }
                  >
                    {Array.from({ length: chapterCount }, (_, i) => (
                      <option value={i} key={i}>
                        第 {i + 1} 章
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <p className="intro">
                <ShieldCheck size={16} /> 检索截至本章，包含之前各卷。章节按建库时的识别顺序编号。
              </p>
            </>
          )}
          {!usable.length && <p className="intro">这本书的卷序或章节记录不完整，暂时不能设置阅读进度。</p>}
          <p className="notice">
            更换阅读范围会清空本页的问答历史和固定片段，防止把旧范围里的情节带入新问题。
          </p>
          {confirm('使用此范围', async () => {
            await choose(limits)
            open(null)
          })}
        </>
      )}
      {panel === 'import' && (
        <>
          <input
            ref={fileInput}
            type="file"
            accept=".txt,.zip"
            multiple
            hidden
            disabled={pending}
            onChange={(e) => {
              selectFiles(Array.from(e.currentTarget.files || []))
              e.currentTarget.value = ''
            }}
          />
          <button
            className="drop"
            disabled={pending}
            onClick={() => fileInput.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              if (!pending) selectFiles(Array.from(e.dataTransfer.files))
            }}
          >
            <FileUp size={26} />
            <b>{files.length ? files.map((f) => f.name).join('、') : '选择或拖入文件'}</b>
            <small>最多 60 份 TXT 或一个可信的 StoryRag 建库包 · 共 128 MB 以内</small>
          </button>
          {!isZip && (
            <label className="field">
              目标书名
              <input
                disabled={pending}
                maxLength={160}
                list="bookNames"
                placeholder="输入新书名，或选择已有书增量更新"
                value={target}
                onChange={(e) => {
                  invalidate()
                  setTarget(e.target.value)
                }}
              />
              <datalist id="bookNames">
                {catalog.books.map((b) => (
                  <option key={b.name}>{b.name}</option>
                ))}
              </datalist>
            </label>
          )}
          {preview?.files && (
            <div className="preview">
              {(['added', 'updated', 'skipped'] as const).map((key) => (
                <p key={key}>
                  <b>
                    {{ added: '新增', updated: '替换', skipped: '跳过' }[key]} {preview.files![key].length}
                  </b>
                  <span>{preview.files![key].join('、') || '—'}</span>
                </p>
              ))}
              <small>预计处理 {preview.estimated_chunks} 个正文分块，保留未选中的卷。</small>
            </div>
          )}
          {preview?.kind === 'zip' && (
            <div className="preview">
              <p>包含 {preview.books.join('、')}</p>
              {replacing && <p>整书替换 {preview.conflicts.join('、')}</p>}
            </div>
          )}
          {replacing && (
            <label className="check warn">
              <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
              确认替换上述{isZip ? '整本书及索引' : '同名文件'}
            </label>
          )}
          {!isZip && <Flow rows={settings.build_flow} />}
          {preview
            ? confirm('确认导入', submit, replacing && !overwrite)
            : confirm('预览变化', showPreview, !files.length || (!isZip && !target.trim()))}
        </>
      )}
      {panel === 'settings' && (
        <>
          <div className="intro">
            <Settings2 size={16} /> 请在本机 .env 中配置密钥和服务地址，修改后重启服务。
          </div>
          <div className="two-fields">
            <label>
              回答模型
              <input value={form.model} onChange={(e) => setForm({ ...form, model: e.target.value })} />
            </label>
            <label>
              保留片段数
              <select
                value={form.top_k}
                onChange={(e) => setForm({ ...form, top_k: Number(e.target.value) })}
              >
                {Array.from({ length: 10 }, (_, i) => (
                  <option key={i}>{i + 1}</option>
                ))}
              </select>
            </label>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={form.analyze_query}
              onChange={(e) => setForm({ ...form, analyze_query: e.target.checked })}
            />
            用模型分析问题与拆分检索
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={form.expand_neighbors}
              onChange={(e) => setForm({ ...form, expand_neighbors: e.target.checked })}
            />
            补充原文前后段
          </label>
          <p className="intro">
            回答密钥{settings.chat_ready ? '已配置' : '未配置'} · 向量编码
            {settings.embedding_ready ? '已配置' : '未配置'}。多路检索每路最多保留 4 个主片段。
          </p>
          <Flow rows={settings.ask_flow} />
          {book?.profiles.length ? (
            <div className="profiles">
              <b>本书建库记录</b>
              {book.profiles.map((p, i) => (
                <div key={i}>
                  {p.version} · 分块 {p.size ?? '未知'} / 重叠 {p.overlap ?? '未知'} · {p.documents} 份
                </div>
              ))}
            </div>
          ) : null}
          {confirm(
            '保存设置',
            async () => {
              const { top_k, model, analyze_query, expand_neighbors } = form
              saveSettings(await api('settings', 'PUT', { top_k, model, analyze_query, expand_neighbors }))
              notify('设置已保存')
              open(null)
            },
            !form.model.trim(),
          )}
        </>
      )}
      {panel === 'aliases' && book && (
        <>
          <p className="intro">为《{book.name}》添加简称或别名。保存后会清空旧问答，以便按新别名检索。</p>
          {aliases.map((a, i) => (
            <div key={i} className="alias">
              <input
                placeholder="别名"
                value={a.alias}
                onChange={(e) => setAlias(i, 'alias', e.target.value)}
              />
              <input
                placeholder="原名"
                value={a.canonical}
                onChange={(e) => setAlias(i, 'canonical', e.target.value)}
              />
              <input
                placeholder="备注"
                value={a.note}
                onChange={(e) => setAlias(i, 'note', e.target.value)}
              />
              <button
                className="icon"
                aria-label="移除别名"
                onClick={() => setAliases(aliases.filter((_, k) => i !== k))}
              >
                <Trash2 />
              </button>
            </div>
          ))}
          <button
            className="outline"
            disabled={!aliasReady}
            onClick={() => setAliases([...aliases, { alias: '', canonical: '', note: '' }])}
          >
            <Plus size={16} />
            新增别名
          </button>
          {confirm(
            '保存别名',
            async () => {
              await api('aliases', 'PUT', { book: book.name, entries: aliases })
              await refresh()
              notify('别名已保存')
              open(null)
            },
            !aliasReady || aliases.some((a) => !a.alias.trim() || !a.canonical.trim()),
          )}
        </>
      )}
      {panel === 'export' && book && (
        <>
          <p>
            将导出《{book.name}》整本书，包括 {book.documents} 份已登记原文、索引和本书别名。
          </p>
          <p className="notice">建库包包含全部章节，即使当前限制了阅读进度。请妥善保管下载文件。</p>
          {confirm('生成 ZIP', async () => {
            start(
              await api('exports', 'POST', {
                book: book.name,
                version: catalog.version,
                request_id: requestId,
              }),
            )
            open(null)
          })}
        </>
      )}
      {panel === 'clear' && (
        <>
          <p>本页问题记录和固定片段将被清空。书籍及索引会保留。</p>
          {confirm('清空对话', async () => {
            await clear()
            open(null)
          })}
        </>
      )}
      {panel === 'quit' && (
        <>
          <p>退出后所有阅读窗口都会断开，临时问答历史将被清空。已导入的书籍会保留。</p>
          {confirm('退出服务', quit)}
        </>
      )}
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
    </Dialog>
  )
}
