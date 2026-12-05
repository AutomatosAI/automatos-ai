'use client'

/**
 * PRD-291 §4.5 — the page's one registry of unsaved parts.
 *
 * `useDraftPart(part)` registers a part for as long as its caller is mounted (a tab stays mounted once
 * opened, so its part does too). `useDraft()` reads the whole page: whether anything is unsaved, which
 * tabs, and the one Save and Discard that act on every part.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { toast } from 'sonner'

import type { AgentPageTab } from '@/lib/agents/agent-address'
import { dirtyTabsOf, discardParts, saveParts, tabsOf } from './draft-model'
import type { DraftPart } from './draft-model'

export type { DraftPart } from './draft-model'

export interface DraftState {
  readonly dirty: boolean
  /** The tabs with unsaved changes, in the tab row's order. */
  readonly dirtyTabs: readonly AgentPageTab[]
  readonly saving: boolean
  /** The last Save's sentence when a part failed; null after a Save that worked, or a Discard. */
  readonly failure: string | null
  /** Saves every dirty part; true when all of them saved. */
  saveAll(): Promise<boolean>
  discardAll(): void
}

interface Registry {
  upsert(part: DraftPart): void
  remove(id: string): void
}

const RegistryContext = createContext<Registry | null>(null)
const DraftContext = createContext<DraftState | null>(null)

type Parts = Readonly<Record<string, DraftPart>>

function withoutPart(parts: Parts, id: string): Parts {
  if (!(id in parts)) return parts
  return Object.fromEntries(Object.entries(parts).filter(([key]) => key !== id))
}

function useDraftActions(list: readonly DraftPart[]) {
  const [saving, setSaving] = useState(false)
  const [failure, setFailure] = useState<string | null>(null)
  const latest = useRef(list)
  latest.current = list
  const saveAll = useCallback(async () => {
    setSaving(true)
    try {
      const outcome = await saveParts(latest.current)
      setFailure(outcome.message)
      if (outcome.message) toast.error(outcome.message)
      return outcome.failed.length === 0
    } finally {
      setSaving(false)
    }
  }, [])
  const discardAll = useCallback(() => {
    discardParts(latest.current)
    setFailure(null)
  }, [])
  return { saving, failure, saveAll, discardAll }
}

export function DraftProvider({ children }: { children: ReactNode }) {
  const [parts, setParts] = useState<Parts>({})
  const registry = useMemo<Registry>(() => ({
    upsert: (part) => setParts((prev) => (prev[part.id] === part ? prev : { ...prev, [part.id]: part })),
    remove: (id) => setParts((prev) => withoutPart(prev, id)),
  }), [])
  const list = useMemo(() => Object.values(parts), [parts])
  const { saving, failure, saveAll, discardAll } = useDraftActions(list)
  const state = useMemo<DraftState>(() => {
    const dirtyTabs = dirtyTabsOf(list)
    return { dirty: list.some((part) => part.dirty), dirtyTabs, saving, failure, saveAll, discardAll }
  }, [list, saving, failure, saveAll, discardAll])
  return (
    <RegistryContext.Provider value={registry}>
      <DraftContext.Provider value={state}>{children}</DraftContext.Provider>
    </RegistryContext.Provider>
  )
}

/** The page's unsaved state. Only inside the agent page. */
export function useDraft(): DraftState {
  const state = useContext(DraftContext)
  if (!state) throw new Error('useDraft must be used inside the agent page (DraftProvider)')
  return state
}

/**
 * Registers `part` while the caller is mounted. Pass a fresh object each render: the registry keeps the
 * latest `save` and `discard`, and re-registers when `id`, `label`, `dirty` or the tabs change.
 */
export function useDraftPart(part: DraftPart): void {
  const registry = useContext(RegistryContext)
  if (!registry) throw new Error('useDraftPart must be used inside the agent page (DraftProvider)')
  const { upsert, remove } = registry
  const latest = useRef(part)
  latest.current = part
  const tabsKey = tabsOf(part).join(' ')
  useEffect(() => {
    upsert({
      id: part.id,
      tab: tabsKey ? (tabsKey.split(' ') as AgentPageTab[]) : [],
      label: part.label,
      dirty: part.dirty,
      save: () => latest.current.save(),
      discard: () => latest.current.discard(),
    })
  }, [upsert, part.id, part.label, part.dirty, tabsKey])
  useEffect(() => () => remove(part.id), [remove, part.id])
}
