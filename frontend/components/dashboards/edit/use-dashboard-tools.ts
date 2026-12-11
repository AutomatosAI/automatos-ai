'use client'

/**
 * PRD-300 §5.13 (US-215, US-217) — what a manager's controls of an open dashboard open, as state: the editor (with
 * the document it starts from), the history, a comparison, the panel for one tile, and the one outcome the page says
 * (a version saved, approved, refused or shown again). The bar's "Change this dashboard" is there only while there
 * is something to change: the change held for this dashboard, else the shown version.
 */
import { useState } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import type { CompareDashboardAgainst } from '@/hooks/use-dashboard-history'
import { useHeldDraft } from '@/lib/dashboards/draft-store'
import type { DashboardAnswer, PageMessage } from '@/lib/dashboards/types'

export interface DashboardTools {
  /** The document the open editor started from, or null while it is closed. */
  readonly editing: PageMessage | null
  /** Opens the editor; undefined while there is nothing to change. */
  readonly startEditing: (() => void) | undefined
  readonly stopEditing: () => void
  readonly history: boolean
  readonly setHistory: (open: boolean) => void
  readonly comparing: CompareDashboardAgainst | null
  readonly compare: (against: CompareDashboardAgainst) => void
  readonly closeCompare: () => void
  /** The tile whose panel opens when changing by saying is drawn again. */
  readonly panelId: string | null
  /** Closes the editor and opens the panel for the tile. */
  readonly sayToAuto: (componentId: string) => void
  readonly outcome: string | null
  /** Says an outcome, closing the editor and the history. */
  readonly say: (sentence: string) => void
}

export function useDashboardTools(answer: DashboardAnswer): DashboardTools {
  const held = useHeldDraft(useWorkspace().workspace?.id)
  const [editing, setEditing] = useState<PageMessage | null>(null)
  const [history, setHistory] = useState(false)
  const [comparing, setComparing] = useState<CompareDashboardAgainst | null>(null)
  const [panelId, setPanelId] = useState<string | null>(null)
  const [outcome, setOutcome] = useState<string | null>(null)
  const base = held !== null && held.draft.dashboard_id === answer.dashboard.id ? held.draft.document : answer.document
  return {
    editing,
    startEditing:
      base === null
        ? undefined
        : () => {
            setOutcome(null)
            setPanelId(null)
            setEditing(base)
          },
    stopEditing: () => setEditing(null),
    history,
    setHistory,
    comparing,
    compare: setComparing,
    closeCompare: () => setComparing(null),
    panelId,
    sayToAuto: (componentId) => {
      setEditing(null)
      setPanelId(componentId)
    },
    outcome,
    say: (sentence) => {
      setEditing(null)
      setHistory(false)
      setOutcome(sentence)
    },
  }
}
