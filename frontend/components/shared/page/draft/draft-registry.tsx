'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — a page's one registry of unsaved parts.
 *
 * `DraftProvider` takes the page's areas (its tabs, its cards), in the page's order, with their labels.
 * `useDraftPart(part)` registers a part for as long as its caller is mounted (an agent's tab stays mounted once
 * opened, so its part does too). `useDraft()` reads the whole page: whether anything is unsaved, in which
 * areas, and the one Save and Discard that act on every part.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { toast } from 'sonner'

import { areasOf, blockedReasonOf, dirtyAreasOf, discardParts, saveParts } from './draft-model'
import type { DraftArea, DraftPart } from './draft-model'

export type { DraftArea, DraftPart } from './draft-model'

export interface DraftState {
  readonly dirty: boolean
  /** The ids of the areas with unsaved changes, in the page's order. */
  readonly dirtyAreas: readonly string[]
  /** The same areas' labels, for the Save bar and the leave question. */
  readonly dirtyLabels: readonly string[]
  readonly saving: boolean
  /** The last Save's sentence when a part failed; null after a Save that worked, or a Discard. */
  readonly failure: string | null
  /** Why Save is off while something is unsaved (a part's `blocked`); null when it may be saved. */
  readonly blocked: string | null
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

export interface DraftProviderProps {
  /** The page's areas, in its order, each with the label the Save bar and the leave question name. */
  readonly areas: readonly DraftArea[]
  readonly children: ReactNode
}

export function DraftProvider({ areas, children }: DraftProviderProps) {
  const [parts, setParts] = useState<Parts>({})
  const registry = useMemo<Registry>(() => ({
    upsert: (part) => setParts((prev) => (prev[part.id] === part ? prev : { ...prev, [part.id]: part })),
    remove: (id) => setParts((prev) => withoutPart(prev, id)),
  }), [])
  const list = useMemo(() => Object.values(parts), [parts])
  const { saving, failure, saveAll, discardAll } = useDraftActions(list)
  const state = useMemo<DraftState>(() => {
    const dirtyAreas = dirtyAreasOf(list, areas)
    return {
      dirty: list.some((part) => part.dirty),
      dirtyAreas: dirtyAreas.map((area) => area.id),
      dirtyLabels: dirtyAreas.map((area) => area.label),
      blocked: blockedReasonOf(list),
      saving, failure, saveAll, discardAll,
    }
  }, [list, areas, saving, failure, saveAll, discardAll])
  return (
    <RegistryContext.Provider value={registry}>
      <DraftContext.Provider value={state}>{children}</DraftContext.Provider>
    </RegistryContext.Provider>
  )
}

/** The page's unsaved state. Only inside a DraftProvider. */
export function useDraft(): DraftState {
  const state = useContext(DraftContext)
  if (!state) throw new Error('useDraft must be used inside a DraftProvider')
  return state
}

/**
 * Registers `part` while the caller is mounted. Pass a fresh object each render: the registry keeps the
 * latest `save` and `discard`, and re-registers when `id`, `label`, `dirty`, `blocked` or the areas change.
 */
export function useDraftPart(part: DraftPart): void {
  const registry = useContext(RegistryContext)
  if (!registry) throw new Error('useDraftPart must be used inside a DraftProvider')
  const { upsert, remove } = registry
  const latest = useRef(part)
  latest.current = part
  const areasKey = JSON.stringify(areasOf(part))
  const { blocked } = part
  useEffect(() => {
    upsert({
      id: part.id,
      area: JSON.parse(areasKey) as string[],
      label: part.label,
      dirty: part.dirty,
      blocked: blocked ?? null,
      save: () => latest.current.save(),
      discard: () => latest.current.discard(),
    })
  }, [upsert, part.id, part.label, part.dirty, blocked, areasKey])
  useEffect(() => () => remove(part.id), [remove, part.id])
}
