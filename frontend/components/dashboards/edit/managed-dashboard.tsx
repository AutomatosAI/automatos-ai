'use client'

/**
 * PRD-300 §5.13 (US-214, US-215, US-217) — an open dashboard below its bar, for a manager: the outcome of the last
 * save, approval or going back; the notice of a change that waits; then changing by saying (the "Tell Auto" bar
 * pinned to the bottom, an unsaved change in place) with, while it is open, the editor (changing by hand, in place:
 * the dashboard itself editable, D24) drawn in place of the dashboard above the same bar; the history and a
 * comparison when opened. What each control opens is `DashboardTools` (./use-dashboard-tools.ts), which the bar shares.
 *
 * The editor and the bar are joined here: the frame's "Ask Auto" attaches its part to the bar (`attachTile`, the one
 * way a tile is asked about), the editor says its change made by hand (`hand`), and a sentence sent while editing
 * leaves the editor keeping that change as the unsaved change, then starts from it. A version saved from the editor
 * clears the bar's sentences, as a save from the bar does.
 */
import { useMemo, useState, type ReactNode } from 'react'

import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import type { DashboardAnswer, DashboardData, PageMessage } from '@/lib/dashboards/types'

import { ChangeBySaying } from '../draft/change-by-saying'
import { Said } from '../draft/draft-parts'
import { CompareDialog } from '../history/compare-dialog'
import { HistorySheet } from '../history/history-sheet'
import { WaitingNotices } from '../history/waiting-notices'
import { DashboardEditor } from './dashboard-editor'
import type { DashboardTools } from './use-dashboard-tools'

export interface ManagedDashboardProps {
  readonly answer: DashboardAnswer
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  readonly tools: DashboardTools
}

/** The editor, joined to the bar: its parts' "Ask Auto" attach them, the tiles attached are outlined. */
function JoinedEditor({ answer, data, tile, tools, base, onHand }: Omit<ManagedDashboardProps, 'renderShown'> & {
  base: PageMessage
  onHand: (hand: PageMessage | null) => void
}) {
  const { tell } = tools
  const ids = tell.attached.ids
  const attaching = useMemo<TileContextValue>(() => ({ ...tile, attachedIds: new Set(ids) }), [tile, ids])
  const saved = (sentence: string) => {
    tell.discard()
    tools.say(sentence)
  }
  return (
    <DashboardEditor answer={answer} data={data} base={base} tile={attaching} onClose={tools.stopEditing}
      onSaved={saved} onAskAuto={tell.attachTile} onHandChange={onHand} />
  )
}

export function ManagedDashboard({ answer, data, tile, renderShown, tools }: ManagedDashboardProps) {
  const [hand, setHand] = useState<PageMessage | null>(null)
  const editing =
    tools.editing === null
      ? null
      : {
          editor: <JoinedEditor answer={answer} data={data} tile={tile} tools={tools} base={tools.editing} onHand={setHand} />,
          hand,
          leave: tools.stopEditing,
        }
  return (
    <>
      {tools.outcome !== null && <Said>{tools.outcome}</Said>}
      <WaitingNotices answer={answer} onCompare={() => tools.compare('waiting')} onDecided={tools.say} />
      <ChangeBySaying answer={answer} data={data} tile={tile} renderShown={renderShown} tell={tools.tell} editing={editing} />
      <HistorySheet
        open={tools.history}
        dashboard={answer.dashboard}
        needsApproval={answer.needs_approval}
        onOpenChange={tools.setHistory}
        onCompare={tools.compare}
        onRestored={tools.say}
      />
      {tools.comparing !== null && <CompareDialog dashboardId={answer.dashboard.id} against={tools.comparing} onClose={tools.closeCompare} />}
    </>
  )
}
