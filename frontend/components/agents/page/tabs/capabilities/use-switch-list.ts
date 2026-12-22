'use client'

/**
 * PRD-291 §4.5, PRD-315 7.5 — one list of switches that waits for the page's Save. A press shows the new state at
 * once and changes nothing on the server; the list keeps what was last saved beside what is shown, so the page
 * knows what is unsaved, Save sends only that, and Discard puts it back.
 *
 * What is held is also kept in a ref (`latest`), because one Save runs the page's parts one after another: a save
 * that follows a read in the same Save must see what that read brought.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { changesOf, sameIds, toggled, withChanges } from './capabilities-model'

export interface SwitchListData<R, K> {
  readonly rows: readonly R[]
  /** The ids that are on, on the server. */
  readonly on: ReadonlySet<K>
}

export interface ReadyList<R, K> {
  readonly state: 'ready'
  readonly rows: readonly R[]
  /** What is on at the last read or save. */
  readonly saved: ReadonlySet<K>
  /** What is on as shown: `saved` with the person's changes. */
  readonly on: ReadonlySet<K>
}

export type SwitchListRead<R, K> = { readonly state: 'loading' } | { readonly state: 'failed' } | ReadyList<R, K>

export interface SwitchListOptions<R, K> {
  /** Changes when the reads must run again (the agent, the workspace); null while they cannot run yet. */
  readonly readKey: string | null
  read(): Promise<SwitchListData<R, K>>
}

export interface SwitchList<R, K> {
  readonly list: SwitchListRead<R, K>
  /** True when what is shown is not what was last saved. */
  readonly dirty: boolean
  /** The list as it stands now, for a Save (see the note above). */
  latest(): SwitchListRead<R, K>
  toggle(id: K): void
  /** What the server now has on. The person's changes since then stay. */
  setSaved(saved: ReadonlySet<K>): void
  discard(): void
  retry(): void
  /** Reads again without a loading state, keeping the person's changes; a failure keeps what is shown. */
  reload(): Promise<void>
}

type Change<T> = (previous: T) => T

/** State whose newest value can be read at once, before the next render. */
function useLatestState<T>(initial: T) {
  const [state, setState] = useState<T>(initial)
  const newest = useRef(state)
  const change = useCallback((next: Change<T>) => {
    newest.current = next(newest.current)
    setState(newest.current)
  }, [])
  const latest = useCallback(() => newest.current, [])
  return { state, change, latest }
}

/** A read's answer: the first one as it is; a later one with the person's changes laid over it. */
function landed<R, K>(previous: SwitchListRead<R, K>, data: SwitchListData<R, K>): SwitchListRead<R, K> {
  const on = previous.state === 'ready' ? withChanges(data.on, changesOf(previous.saved, previous.on)) : data.on
  return { state: 'ready', rows: data.rows, saved: data.on, on }
}

export function useSwitchList<R, K>(options: SwitchListOptions<R, K>): SwitchList<R, K> {
  const { state: list, change, latest } = useLatestState<SwitchListRead<R, K>>({ state: 'loading' })
  const read = useRef(options.read)
  read.current = options.read
  // Only the newest read lands: an older answer may not have what was saved since.
  const newestRead = useRef(0)
  const { readKey } = options

  const reload = useCallback(async (): Promise<void> => {
    const mine = newestRead.current + 1
    newestRead.current = mine
    try {
      const data = await read.current()
      if (newestRead.current === mine) change((previous) => landed(previous, data))
    } catch (error: unknown) {
      console.error('A Capabilities list did not load:', error)
      if (newestRead.current === mine) change((previous) => (previous.state === 'ready' ? previous : { state: 'failed' }))
    }
  }, [change])

  const retry = useCallback(() => {
    change(() => ({ state: 'loading' }))
    void reload()
  }, [change, reload])

  useEffect(() => {
    if (readKey === null) return undefined
    retry()
    return () => { newestRead.current += 1 }
  }, [readKey, retry])

  const toggle = useCallback((id: K) => {
    change((previous) => (previous.state === 'ready' ? { ...previous, on: toggled(previous.on, id) } : previous))
  }, [change])
  const setSaved = useCallback((saved: ReadonlySet<K>) => {
    change((previous) => (previous.state === 'ready' ? { ...previous, saved } : previous))
  }, [change])
  const discard = useCallback(() => {
    change((previous) => (previous.state === 'ready' ? { ...previous, on: previous.saved } : previous))
  }, [change])

  const dirty = list.state === 'ready' && !sameIds(list.saved, list.on)
  return { list, dirty, latest, toggle, setSaved, discard, retry, reload }
}
