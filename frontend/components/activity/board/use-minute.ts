/**
 * The minute now, as a number that changes once a minute. A card is drawn again only when its ticket changes, but it
 * also says how long ago the ticket started and whether it is overdue: handed this, it says so to the minute.
 */
import { useEffect, useState } from 'react'

export const MINUTE_MS = 60_000

const minuteNow = () => Math.floor(Date.now() / MINUTE_MS)

export function useMinute(): number {
  const [minute, setMinute] = useState(minuteNow)
  useEffect(() => {
    const timer = setInterval(() => setMinute(minuteNow()), MINUTE_MS)
    return () => clearInterval(timer)
  }, [])
  return minute
}
