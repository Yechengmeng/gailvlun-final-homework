export type MistakeSource = 'diagnosis' | 'quiz' | 'exam' | 'manual'
export type MistakeDraft = {
  title: string; chapter_id: string | null; error_tag: string
  problem: string; wrong_attempt: string; right_method: string; reminder: string
}
export type Mistake = MistakeDraft & {
  id: number; source_type: MistakeSource; source_key: string; chapter_auto?: boolean
  references: { title: string; printed_page: number; pdf_page: number; verified?: boolean }[]
  retest_case: string | null; retest_params: Record<string, boolean | number | string | number[]> | null
  confidence: number | null; mastered: boolean; due_review: boolean; high_confidence_wrong: boolean
}
export type MistakeList = { items: Mistake[]; count: number; total: number; chapters: { id: string | null; title: string; count: number }[] }

export async function notebookRequest<T>(url: string, method = 'GET', body?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch(url, { method, signal, ...(body && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) })
  if (!response.ok) {
    const detail: unknown = await response.json().then((data) => data.detail).catch(() => null)
    throw new Error(typeof detail === 'string' ? detail : `错题本请求失败（${response.status}）。`)
  }
  return response.status === 204 ? undefined as T : response.json() as Promise<T>
}
