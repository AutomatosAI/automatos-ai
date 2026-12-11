'use client'

/**
 * PRD-300 §5.10, §5.13 (US-212) — Refresh on an open dashboard (./refresh-lock.ts holds the rules): asking once
 * (`useRefreshDashboard`), what the button says while the answer is out, the lock after an answer or a 429 with the
 * seconds left, and whether the tiles of a connected app say "Refreshing". A clock ticks each second only while a
 * lock or a refresh is running, so the seconds and the end of the lock are drawn on time.
 */
import { useCallback, useEffect, useState } from 'react'

import { useRefreshDashboard } from '@/hooks/use-dashboard-edit'
import { retryAfterSeconds } from '@/lib/dashboards/requests'

import {
  askedAt,
  lockAfterAnswer,
  lockAfterRefusal,
  secondsLeft,
  stillRefreshing,
  type RefreshAsked,
  type RefreshLock,
} from './refresh-lock'

const TICK_MS = 1000

export interface RefreshControl {
  /** The request is out: the button says "Refreshing". */
  readonly asking: boolean
  /** Refresh cannot be pressed now. */
  readonly locked: boolean
  /** The lock follows an answer ("Refreshed just now"), not a refusal. */
  readonly done: boolean
  /** The seconds until it can be pressed again; 0 when it can. */
  readonly waitSeconds: number
  /** The tiles of a connected app say "Refreshing". */
  readonly refreshing: boolean
  readonly ask: () => void
}

/** Now, in ms, read again each second while `running`; the setter moves it at once when something starts. */
function useClock(running: boolean): readonly [number, (now: number) => void] {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!running) return undefined
    const timer = window.setInterval(() => setNow(Date.now()), TICK_MS)
    return () => window.clearInterval(timer)
  }, [running])
  return [now, setNow]
}

/** Reads the figures again once, at the time the refresh's run should have ended. */
function useReadAfter(asked: RefreshAsked | null, readAgain: () => void): void {
  useEffect(() => {
    if (asked === null) return undefined
    const timer = window.setTimeout(readAgain, Math.max(0, asked.readAt - Date.now()))
    return () => window.clearTimeout(timer)
  }, [asked, readAgain])
}

/**
 * Refresh for dashboard `id`. `refreshedAt` is the latest figures' time (from `/data`, else the read); `readAgain`
 * reads `/data` again.
 */
export function useRefreshControl(id: string, refreshedAt: string | null, readAgain: () => void): RefreshControl {
  const { mutate, isLoading } = useRefreshDashboard(id)
  const [lock, setLock] = useState<RefreshLock | null>(null)
  const [asked, setAsked] = useState<RefreshAsked | null>(null)
  const [now, setNow] = useClock(lock !== null || asked !== null)
  useReadAfter(asked, readAgain)

  useEffect(() => {
    if (lock !== null && now >= lock.until) setLock(null)
    if (asked !== null && now >= asked.until) setAsked(null)
  }, [now, lock, asked])

  const ask = useCallback(() => {
    mutate(undefined, {
      onSuccess: (answer) => {
        const at = Date.now()
        setNow(at)
        setLock(lockAfterAnswer(at))
        setAsked(askedAt(at, answer.next_tick_seconds))
      },
      onError: (error) => {
        const seconds = retryAfterSeconds(error)
        if (seconds === null) return
        const at = Date.now()
        setNow(at)
        setLock(lockAfterRefusal(at, seconds))
      },
    })
  }, [mutate, setNow])

  const waitSeconds = lock === null ? 0 : secondsLeft(lock.until, now)
  return {
    asking: isLoading,
    locked: waitSeconds > 0,
    done: lock?.done === true,
    waitSeconds,
    refreshing: stillRefreshing(asked, refreshedAt, now),
    ask,
  }
}
