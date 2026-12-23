'use client'

/**
 * PRD-291 §4.5 — one list of switches that save at once, as the Configure popup's did: a press turns the
 * switch at once and calls the route; on success the row says "Saved", on failure the switch goes back and
 * the row says so (the popup only logged it). The list's switches are held while one saves, as in the popup,
 * so two presses never race on one route. No draft part: nothing here waits for the page's Save.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { MutableRefObject } from 'react'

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
  return { list, setList, retry, read }
}

interface SaveGate {
  readonly inFlight: boolean
  /** How many saves have started, so a read can tell that one started after it. */
  readonly started: number
  /** A read was asked for, or overtaken, while a save was in flight: read once that save settles. */
  readonly rereadWanted: boolean
}

type SetList<R, K> = (list: SwitchListRead<R, K>) => void

/**
 * Reading the list again without undoing a switch: a read never lands over a save in flight (its answer may
 * predate the press). It waits for the save, or, when a save started after it, is dropped and read again
 * once that save settles. An answer after unmount is ignored.
 */
function useGuardedReload<R, K>(read: MutableRefObject<() => Promise<SwitchListData<R, K>>>, setList: SetList<R, K>) {
  const mounted = useRef(true)
  const gate = useRef<SaveGate>({ inFlight: false, started: 0, rereadWanted: false })
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])

  const reload = useCallback(function reloadList(): void {
    if (gate.current.inFlight) { gate.current = { ...gate.current, rereadWanted: true }; return }
    const startedBefore = gate.current.started
    read.current()
      .then((data) => {
        if (!mounted.current) return
        if (gate.current.started !== startedBefore) { reloadList(); return }
        setList({ state: 'ready', ...data })
      })
      .catch((error: unknown) => console.error('A Capabilities list did not read again:', error))
  }, [read, setList])

  const saveStarted = useCallback(() => {
    gate.current = { ...gate.current, inFlight: true, started: gate.current.started + 1 }
  }, [])
  const saveSettled = useCallback(() => {
    const { rereadWanted } = gate.current
    gate.current = { ...gate.current, inFlight: false, rereadWanted: false }
    if (rereadWanted && mounted.current) reload()
  }, [reload])
  return { reload, saveStarted, saveSettled }
}

export function useSwitchList<R, K>(options: SwitchListOptions<R, K>): SwitchList<R, K> {
  const { list, setList, retry, read } = useListRead(options)
  const { reload, saveStarted, saveSettled } = useGuardedReload(read, setList)
  const [saving, setSaving] = useState(false)
  const [outcome, setOutcome] = useState<RowOutcome<K> | null>(null)

  const toggle = async (id: K) => {
    if (list.state !== 'ready' || saving) return
    const before = list.on
    const next = toggled(before, id)
    setList((prev) => withOn(prev, next))
    setSaving(true)
    setOutcome(null)
    saveStarted()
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
      saveSettled()
    }
  }

  return { list, saving, outcome, toggle, retry, reload }
}
