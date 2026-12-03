'use client'

/**
 * PRD-290 §4.5 — one list of switches that save at once, as the Configure popup's did: a press turns the
 * switch at once and calls the route; on success the row says "Saved", on failure the switch goes back and
 * the row says so (the popup only logged it). The list's switches are held while one saves, as in the popup,
 * so two presses never race on one route. No draft part: nothing here waits for the page's Save.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { toggled } from './capabilities-model'

export interface SwitchListData<R, K> {
  readonly rows: readonly R[]
  readonly on: ReadonlySet<K>
}

export type SwitchListRead<R, K> =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | ({ readonly state: 'ready' } & SwitchListData<R, K>)

export interface RowOutcome<K> {
  readonly id: K
  readonly saved: boolean
}

export interface SwitchListOptions<R, K> {
  /** Changes when the reads must run again (the agent, the workspace); null while they cannot run yet. */
  readonly readKey: string | null
  read(): Promise<SwitchListData<R, K>>
  /** Saves one switch: the full set after the press, the switch pressed, and whether it was on. */
  persist(next: ReadonlySet<K>, id: K, wasOn: boolean): Promise<void>
  /** Runs after a switch saved. */
  onSaved?(): void
}

export interface SwitchList<R, K> {
  readonly list: SwitchListRead<R, K>
  readonly saving: boolean
  readonly outcome: RowOutcome<K> | null
  toggle(id: K): Promise<void>
  retry(): void
  /** Reads again without a loading state (a failure keeps what is shown). */
  reload(): void
}

function withOn<R, K>(list: SwitchListRead<R, K>, on: ReadonlySet<K>): SwitchListRead<R, K> {
  return list.state === 'ready' ? { ...list, on } : list
}

function useListRead<R, K>(options: SwitchListOptions<R, K>) {
  const [list, setList] = useState<SwitchListRead<R, K>>({ state: 'loading' })
  const [attempt, setAttempt] = useState(0)
  const read = useRef(options.read)
  read.current = options.read
  const { readKey } = options

  useEffect(() => {
    if (readKey === null) return undefined
    let live = true
    setList({ state: 'loading' })
    read.current()
      .then((data) => { if (live) setList({ state: 'ready', ...data }) })
      .catch((error: unknown) => {
        console.error('A Capabilities list did not load:', error)
        if (live) setList({ state: 'failed' })
      })
    return () => { live = false }
  }, [readKey, attempt])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])
  const reload = useCallback(() => {
    read.current()
      .then((data) => setList({ state: 'ready', ...data }))
      .catch((error: unknown) => console.error('A Capabilities list did not read again:', error))
  }, [])
  return { list, setList, retry, reload }
}

export function useSwitchList<R, K>(options: SwitchListOptions<R, K>): SwitchList<R, K> {
  const { list, setList, retry, reload } = useListRead(options)
  const [saving, setSaving] = useState(false)
  const [outcome, setOutcome] = useState<RowOutcome<K> | null>(null)

  const toggle = async (id: K) => {
    if (list.state !== 'ready' || saving) return
    const before = list.on
    const next = toggled(before, id)
    setList((prev) => withOn(prev, next))
    setSaving(true)
    setOutcome(null)
    try {
      await options.persist(next, id, before.has(id))
      setOutcome({ id, saved: true })
      options.onSaved?.()
    } catch (error: unknown) {
      console.error('A switch did not save:', error)
      setList((prev) => withOn(prev, before))
      setOutcome({ id, saved: false })
    } finally {
      setSaving(false)
    }
  }

  return { list, saving, outcome, toggle, retry, reload }
}
