import { useEffect, useId, useState } from 'react'
import {
  BookOpen,
  Bookmark,
  BookmarkCheck,
  ChevronLeft,
  ChevronRight,
  Copy,
  Feather,
  FileText,
  Quote,
  Search,
  X,
} from 'lucide-react'
import { api, type Citation, type Passage, type Pin, type Turn } from './api'

export function Cover({ title, small = false }: { title: string; small?: boolean }) {
  const id = useId()
  const color = Array.from(title).reduce((n, c) => n + c.charCodeAt(0), 0) % 4
  return (
    <div className={'cover cover-' + color + (small ? ' miniature' : '')} aria-hidden="true">
      <svg viewBox="0 0 144 196" preserveAspectRatio="xMidYMid slice">
        <defs>
          <linearGradient id={id} x2="0" y2="1">
            <stop stopColor="var(--cover-top)" />
            <stop offset="1" stopColor="var(--cover-base)" />
          </linearGradient>
        </defs>
        <rect width="144" height="196" fill={'url(#' + id + ')'} />
        <g fill="none" stroke="#f2ddb2" strokeWidth=".65" opacity=".85">
          <rect x="12" y="6" width="126" height="184" />
          <path d="M16 15V10h6M128 10h6v5M16 181v5h6M128 186h6v-5" />
          <path d="M45 27h22m16 0h22M71 27l4-4 4 4-4 4z" />
        </g>
        <circle cx="95" cy="107" r="21" fill="#f3d89e" />
        <path d="M0 118q24-17 43-5l47 16 25-15 29-9v87H0Z" fill="#a6b5a0" opacity=".75" />
        <path d="M0 126l33-12 50 21 61-20v81H0Z" fill="var(--cover-base)" opacity=".75" />
        <path d="M0 140q54-9 88-3t56-1v60H0Z" fill="var(--cover-base)" />
        <path d="M40 128l4-31h9l4 34zM44 91h9v5h-9z" fill="#eee3c5" />
        <path d="M42 91l6-6 7 6zM42 96h13v2H42zM47 106h3v5h-3z" fill="#102f30" />
        <path d="M45 93L7 88v13z" fill="#f5e3ad" opacity=".46" />
        <path d="M0 130l39-6 16 2 19 12-74 9z" fill="#102f30" />
        <path d="M91 84q4-2 7 2 2-5 6-5m5-5q3-1 5 2 1-4 5-4" fill="none" stroke="#f5e5ba" strokeWidth="1" />
        {Array.from({ length: 14 }, (_, i) => (
          <path
            key={i}
            d={'M14 ' + (142 + i * 3.4) + ' q28 ' + ((i % 4) + 2) + ' 60 0t62 1'}
            fill="none"
            stroke="#e7d9b6"
            opacity={i % 3 === 0 ? '.53' : '.25'}
            strokeWidth=".7"
          />
        ))}
        <path d="M7 0v196" stroke="#071e23" strokeWidth="3" opacity=".28" />
      </svg>
      <strong>{title}</strong>
    </div>
  )
}

export function Answer({ turn, focus, pick }: { turn: Turn; focus: string; pick: (key: string) => void }) {
  const evidence = turn.evidence
  const citationIds = [...new Set(turn.citations.map((item) => item.evidence_id))]
  const numbered = (key: string) => evidence.findIndex((item) => item.id === key) + 1
  const marks = new Map<number, Set<string>>()
  for (const c of turn.citations) {
    const pos = turn.answer.indexOf(c.claim)
    const end = pos < 0 ? turn.answer.length : pos + c.claim.length
    if (!marks.has(end)) marks.set(end, new Set())
    marks.get(end)!.add(c.evidence_id)
  }
  let offset = 0
  const sentences = [...marks.keys()]
    .sort((a, b) => a - b)
    .map((end) => {
      const text = turn.answer.slice(offset, end)
      offset = end
      return (
        <span key={end}>
          {text}
          {[...marks.get(end)!].map((id) => (
            <button
              key={id}
              className={'footnote' + (focus === id ? ' selected' : '')}
              aria-label={'查看引文 ' + numbered(id)}
              onClick={() => pick(id)}
            >
              {numbered(id)}
            </button>
          ))}
        </span>
      )
    })
  return (
    <article className="turn">
      <div className="question">
        <span>我的提问</span>
        <h1>{turn.question}</h1>
      </div>
      <div className="answer-heading">
        <Feather size={19} />
        StoryRag
        <small>
          {turn.blocked
            ? '需核对'
            : turn.mode === 'insufficient'
              ? '证据不足'
              : citationIds.length
                ? citationIds.length + ' 处原文定位'
                : '综合分析'}
        </small>
      </div>
      <div className="answer-text">
        {sentences}
        {turn.answer.slice(offset)}
      </div>
      {evidence.length > 0 && (
        <div className="refs">
          <p className="label">
            <Quote size={14} /> {citationIds.length ? '引用原文' : '相关片段'}
          </p>
          {(citationIds.length ? citationIds : evidence.map((r) => r.id)).map((id) => {
            const ref = evidence.find((e) => e.id === id)
            if (!ref) return null
            return (
              <button
                className={'ref' + (focus === id ? ' current' : '')}
                key={ref.id}
                onClick={() => pick(ref.id)}
              >
                <span>{numbered(ref.id)}</span>
                <span>
                  {ref.synthetic
                    ? '角色索引'
                    : [ref.volume, ref.chapter || ref.source].filter(Boolean).join(' · ')}
                </span>
                <ChevronRight size={15} />
              </button>
            )
          })}
        </div>
      )}
      <details className="diagnostics">
        <summary>检索详情</summary>
        <p>
          {turn.characters.toLocaleString()} 个证据字符 · {turn.routes.length} 路检索 · {evidence.length}{' '}
          个片段
        </p>
        {turn.routes.map((route, i) => (
          <p key={i}>
            第 {i + 1} 路　{route.join('、') || '未命中'}
          </p>
        ))}
        {evidence.map((ref) => (
          <button key={ref.id} onClick={() => pick(ref.id)}>
            {ref.id}　{ref.chapter || ref.source}　{ref.score.toFixed(3)}
            {ref.expanded ? ' · 邻文' : ''}
          </button>
        ))}
      </details>
    </article>
  )
}

function Highlight({ text, quotes, chapter }: { text: string; quotes: Citation[]; chapter: string }) {
  const chars = Array.from(text)
  const spans: [number, number][] = []
  for (const q of [...quotes].sort((a, b) => a.start - b.start)) {
    const last = spans.at(-1)
    if (last && last[1] >= q.start) last[1] = Math.max(last[1], q.end)
    else spans.push([q.start, q.end])
  }
  const title = text.match(/^[^\n]*\n\s*/)?.[0] || ''
  const titleLength = Array.from(title).length
  // Keep offsets in Python code points. Show a repeated heading only when the model quoted it.
  let offset = title.trim() === chapter && quotes.every((q) => q.start >= titleLength) ? titleLength : 0
  return (
    <>
      {spans.map(([start, end]) => {
        const before = chars.slice(offset, start).join('')
        offset = end
        return (
          <span key={start}>
            {before}
            <mark>{chars.slice(start, end).join('')}</mark>
          </span>
        )
      })}
      {chars.slice(offset).join('')}
    </>
  )
}

type SourceProps = {
  turn?: Turn
  focus: string
  pick: (id: string) => void
  pins: Pin[]
  toggle: (pin: Pin) => void
  back: () => void
  notify: (s: string) => void
  mobile: boolean
}

export function Source({ turn, focus, pick, pins, toggle, back, notify, mobile }: SourceProps) {
  const refs = turn?.evidence || []
  const current = refs.findIndex((r) => r.id === focus)
  const meta = refs[current]
  // Shift the window at either end so the nearest pages fill the available slots.
  const start = (size: number) => Math.max(0, Math.min(current - Math.floor(size / 2), refs.length - size))
  const wideStart = start(5)
  const compactStart = start(3)
  const [passage, setPassage] = useState<Passage | null>(null)
  const [error, setError] = useState('')
  const pinned = pins.some((p) => p.answer_id === turn?.id && p.evidence_id === focus)
  useEffect(() => {
    let ignore = false
    setPassage(null)
    setError('')
    if (turn && meta)
      api<Passage>('answers/' + turn.id + '/evidence/' + meta.id)
        .then((p) => {
          if (!ignore) setPassage(p)
        })
        .catch((e) => {
          if (!ignore) setError(e.message)
        })
    return () => {
      ignore = true
    }
  }, [turn?.id, meta?.id])
  useEffect(() => {
    const container = document.querySelector('.passage')
    if (container) {
      const mark = container.querySelector('mark')
      container.scrollTop = mark ? Math.max(0, mark.offsetTop - container.clientHeight * 0.28) : 0
    }
  }, [passage, mobile])
  return (
    <section className={'source' + (mobile ? ' mobile-visible' : '')} aria-label="核对原文">
      <header className="source-header">
        <h2>
          <BookOpen size={18} /> 核对原文
        </h2>
        {meta && (
          <nav className="pager" aria-label={`原文片段，共 ${refs.length} 页`}>
            <button
              className="icon"
              aria-label="上一片段"
              disabled={!current}
              onClick={() => pick(refs[current - 1].id)}
            >
              <ChevronLeft />
            </button>
            {refs.slice(wideStart, wideStart + 5).map((ref, offset) => {
              const index = wideStart + offset
              const nearby = index >= compactStart && index < compactStart + 3
              return (
                <button
                  key={ref.id}
                  className={nearby ? 'page nearby' : 'page'}
                  aria-label={`第 ${index + 1} 个片段`}
                  aria-current={index === current ? 'page' : undefined}
                  title={`第 ${index + 1} / ${refs.length} 个片段 · ${ref.chapter || ref.source}`}
                  onClick={() => pick(ref.id)}
                >
                  {index + 1}
                </button>
              )
            })}
            <button
              className="icon"
              aria-label="下一片段"
              disabled={current === refs.length - 1}
              onClick={() => pick(refs[current + 1].id)}
            >
              <ChevronRight />
            </button>
          </nav>
        )}
        <button className="icon mobile-close" aria-label="返回问答" onClick={back}>
          <X />
        </button>
      </header>
      {!meta || !turn ? (
        <div className="source-empty">
          <div className="paper">
            <FileText size={29} />
            <Search size={22} />
          </div>
          <h3>原文随回答一起出现</h3>
          <p>
            点选回答中的引文编号，
            <br />
            在这里查看原句和上下文。
          </p>
        </div>
      ) : (
        <>
          <div className="source-meta">
            <span>{meta.volume || meta.source}</span>
            <h3>{meta.chapter || meta.source}</h3>
            <div className="source-sub">
              {meta.synthetic
                ? '合成人物索引，需回到正文核实'
                : passage?.quotes.length
                  ? '已高亮引文'
                  : '检索相关片段'}
              {meta.expanded && ' · 含上下文'}
            </div>
          </div>
          <div className="passage" tabIndex={0}>
            {error ||
              (passage && passage.id === focus ? (
                <Highlight {...passage} chapter={meta.chapter} />
              ) : (
                '正在载入原文…'
              ))}
          </div>
          <div className="source-actions">
            <button
              className={'outline pin' + (pinned ? ' pinned' : '')}
              disabled={!passage}
              onClick={() =>
                toggle({ answer_id: turn.id, evidence_id: focus, label: meta.chapter || meta.source })
              }
            >
              {pinned ? <BookmarkCheck size={17} /> : <Bookmark size={17} />}
              {pinned ? '已固定 · 移除' : '固定到下一问'}
            </button>
            <button
              className="icon"
              title="复制片段"
              aria-label="复制片段"
              disabled={!passage}
              onClick={() =>
                navigator.clipboard.writeText(passage!.text).then(
                  () => notify('片段已复制'),
                  () => notify('请手动选择原文复制'),
                )
              }
            >
              <Copy />
            </button>
          </div>
        </>
      )}
    </section>
  )
}
