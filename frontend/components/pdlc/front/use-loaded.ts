'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import { errorText, type ErrorText } from '@/lib/error-text'

export interface Loaded<T> {
  readonly data: T | null
  readonly error: ErrorText | null
  readonly loading: boolean
  /** Asks again. The last answer stays while it does. */
  readonly reload: () => Promise<void>
}

/**
 * One read of the server, asked again whenever `load` changes (keep it in a useCallback). A late answer to an older
 * question is dropped. What failed keeps the last answer, if there was one, and says so in `error`.
 */
export function useLoaded<T>(load: (() => Promise<T>) | null, failed: string): Loaded<T> {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<ErrorText | null>(null)
  const [loading, setLoading] = useState(load !== null)
  const generation = useRef(0)

  const reload = useCallback(async () => {
    if (!load) return
    const mine = ++generation.current
    setLoading(true)
    setError(null)
    try {
      const next = await load()
      if (mine === generation.current) setData(next)
    } catch (err) {
      if (mine === generation.current) setError(errorText(err, failed))
    } finally {
      if (mine === generation.current) setLoading(false)
    }
  }, [load, failed])

  useEffect(() => {
    setData(null)
    setError(null)
    setLoading(load !== null)
    void reload()
    return () => {
      generation.current += 1
    }
  }, [load, reload])

  return { data, error, loading, reload }
}

const AWAY_MS = 60_000

/** Asks again when someone comes back to a page that was out of sight for a minute or more: much may have happened. */
export function useAskOnReturn(ask: () => void): void {
  const latest = useRef(ask)
  latest.current = ask
  useEffect(() => {
    let left: number | null = document.visibilityState === 'hidden' ? Date.now() : null
    const look = () => {
      if (document.visibilityState === 'hidden') {
        left = Date.now()
        return
      }
      if (left !== null && Date.now() - left >= AWAY_MS) latest.current()
      left = null
    }
    document.addEventListener('visibilitychange', look)
    return () => document.removeEventListener('visibilitychange', look)
  }, [])
}

const WAIT_MS = 10_000

/** Asks again every few seconds while `active`: something is running, and the page should say when it is done. */
export function useAskAgain(active: boolean, ask: () => Promise<void>, everyMs: number = WAIT_MS): void {
  const latest = useRef(ask)
  latest.current = ask
  useEffect(() => {
    if (!active) return undefined
    let timer: ReturnType<typeof setTimeout> | null = null
    let stopped = false
    const wait = () => {
      timer = setTimeout(async () => {
        if (document.visibilityState !== 'hidden') await latest.current()
        if (!stopped) wait()
      }, everyMs)
    }
    wait()
    return () => {
      stopped = true
      if (timer !== null) clearTimeout(timer)
    }
  }, [active, everyMs])
}
