'use client'

/**
 * PRD-300 §5.13 (US-214, US-215, US-217) — an open dashboard below its bar, for a manager: the outcome of the last
 * save, approval or going back; the notice of a change that waits; then either the editor (changing by hand, in
 * place: the dashboard itself editable, D24) or
 * changing by saying (the box, the panel for one tile, an unsaved change in place); the history and a comparison
 * when opened. What each control opens is `DashboardTools` (./use-dashboard-tools.ts), which the bar shares.
 */
import type { ReactNode } from 'react'

import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import type { DashboardAnswer, DashboardData } from '@/lib/dashboards/types'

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

export function ManagedDashboard({ answer, data, tile, renderShown, tools }: ManagedDashboardProps) {
  return (
    <>
      {tools.outcome !== null && <Said>{tools.outcome}</Said>}
      <WaitingNotices answer={answer} onCompare={() => tools.compare('waiting')} onDecided={tools.say} />
      {tools.editing !== null ? (
        <DashboardEditor
          answer={answer}
          data={data}
          base={tools.editing}
          tile={tile}
          onClose={tools.stopEditing}
          onSaved={tools.say}
          onSayToAuto={tools.sayToAuto}
        />
      ) : (
        <ChangeBySaying answer={answer} data={data} tile={tile} renderShown={renderShown} initialPanelId={tools.panelId} />
      )}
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
