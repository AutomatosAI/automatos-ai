const MINUTE_MS = 60_000
const MINUTES_PER_HOUR = 60
const HOURS_PER_DAY = 24
const DAYS_PER_WEEK = 7

/** How long ago a chat started, in the few letters a narrow row has room for: "now", "5m", "3h", "2d", "4 Dec". */
export function threadTime(startedAt: string | undefined): string {
  if (!startedAt) return ''
  const started = new Date(startedAt)
  const minutes = Math.floor((Date.now() - started.getTime()) / MINUTE_MS)
  if (minutes < 1) return 'now'
  if (minutes < MINUTES_PER_HOUR) return `${minutes}m`
  const hours = Math.floor(minutes / MINUTES_PER_HOUR)
  if (hours < HOURS_PER_DAY) return `${hours}h`
  const days = Math.floor(hours / HOURS_PER_DAY)
  if (days < DAYS_PER_WEEK) return `${days}d`
  return started.toLocaleDateString('en-GB', { month: 'short', day: 'numeric' })
}
