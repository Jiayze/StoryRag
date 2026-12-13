export type Volume = { index: number; label: string; chunks: number }
export type ReadingVolume = { index: number; label: string; chapters: number }
export type Profile = { version: string; size: number | null; overlap: number | null; documents: number }
export type Book = {
  name: string
  volumes: Volume[]
  reading: ReadingVolume[]
  documents: number
  chapters: number
  chunks: number
  profiles: Profile[]
}
export type Catalog = {
  books: Book[]
  unavailable: string[]
  indexed: number
  discovered: number
  vectors: number
  version: string
}
export type Scope = {
  book: string
  volumes: number[]
  through: { volume_index: number; chapter_index: number } | null
}
export type Reference = {
  id: string
  source: string
  volume: string
  chapter: string
  score: number
  expanded: boolean
  synthetic: boolean
}
export type Citation = { claim: string; evidence_id: string; quote: string; start: number; end: number }
export type Passage = { text: string; id: string; quotes: Citation[] }
export type Pin = { answer_id: string; evidence_id: string; label: string }
export type Turn = {
  id: string
  question: string
  answer: string
  blocked: boolean
  mode: string
  evidence: Reference[]
  citations: Citation[]
  routes: string[][]
  characters: number
}
export type Job = {
  id: string
  kind: 'question' | 'import' | 'export'
  status: string
  phase: string
  percent: number | null
  error: string | null
  question: string | null
  result: { answer_id?: string; book?: string; books?: string[] } | null
}
export type Session = { scope: Scope | null; turns: Turn[]; current: Job | null }
export type Preferences = {
  model: string
  top_k: number
  expand_neighbors: boolean
  analyze_query: boolean
  chat_ready: boolean
  embedding_ready: boolean
  build_flow: string[]
  ask_flow: string[]
}
export type Alias = { alias: string; canonical: string; note: string }
export type Preview = {
  id: string
  version: string
  kind: 'txt' | 'zip'
  books: string[]
  conflicts: string[]
  files?: { added: string[]; updated: string[]; skipped: string[] }
  estimated_chunks?: number
}

const key = 'storyrag.session'
export class RequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
  }
}

export const draftKey = 'storyrag.draft'
export const lastJobKey = 'storyrag.last-completed'
// An independent tab opened with window.open may start with a copy of sessionStorage.
const launchCode = new URLSearchParams(location.hash.slice(1)).get('code')
if (launchCode) {
  history.replaceState(null, '', location.pathname)
  for (const item of [key, draftKey, lastJobKey]) sessionStorage.removeItem(item)
}
export function active(job: Job | null): boolean {
  return !!job && ['running', 'queued', 'cancelling'].includes(job.status)
}

async function request(path: string, method: string, body?: unknown) {
  const token = sessionStorage.getItem(key)
  const headers = new Headers()
  if (token) headers.set('Authorization', 'Bearer ' + token)
  const multipart = body instanceof FormData
  if (body && !multipart) headers.set('Content-Type', 'application/json')
  let response: Response
  try {
    response = await fetch('/api/' + path, {
      method,
      headers,
      body: multipart ? body : body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new Error('未连接到本机服务，正在等待重新连接。')
  }
  if (!response.ok) {
    const message = await response.json().catch(() => ({}))
    if (response.status === 401) sessionStorage.removeItem(key)
    throw new RequestError(message.detail || '请求失败，请稍后再试。', response.status)
  }
  return response
}

export async function api<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  return (await request(path, method, body)).json()
}

export async function signIn() {
  if (launchCode) {
    const data = await api<{ token: string }>('launch', 'POST', { code: launchCode })
    sessionStorage.setItem(key, data.token)
  }
}

export async function download(job: Job) {
  const blob = await (await request('jobs/' + job.id + '/download', 'GET')).blob()
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = (job.result?.book || 'StoryRag') + '.zip'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}

export const whole = (book: string): Scope => ({ book, volumes: [], through: null })
export function scopeLabel(scope: Scope, book: Book) {
  if (scope.through) {
    const { volume_index, chapter_index } = scope.through
    const name = book.reading.find((v) => v.index === volume_index)?.label
    return '读至 ' + (name || '第' + volume_index + '卷') + ' · 第 ' + (chapter_index + 1) + ' 章'
  }
  if (scope.volumes.length) {
    return book.volumes
      .filter((v) => scope.volumes.includes(v.index))
      .map((v) => v.label)
      .join('、')
  }
  return '全书'
}
