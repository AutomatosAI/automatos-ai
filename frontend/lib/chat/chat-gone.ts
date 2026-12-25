import { refusalOf } from '@/lib/proactive/wire'

/** Not found, or not this person's or workspace's: asking again answers the same. */
const GONE_STATUSES: ReadonlySet<number> = new Set([403, 404])

/** Whether a chat that could not be read is gone, so its tab closes. After any other failure (offline, the API restarting) the tab stays. */
export function isChatGone(error: unknown): boolean {
  const status = refusalOf(error)?.status ?? null
  return status !== null && GONE_STATUSES.has(status)
}
