'use client'

/**
 * PRD-300 §5.13 (US-214) — an open dashboard, for a manager: changing it by saying. Under the bar, the slim box
 * "What should change?" with Send; while Auto works, the working line; Auto's words in one note, with "Nothing was
 * added" where no draft came back. A tile's menu "Change" opens the panel at the side for that tile (the tile is
 * marked selected). The change that comes back is drawn in place of the shown version through `UnsavedChangeView`
 * (the band, the parts that differ marked "Changed, not saved", Save this version, Discard).
 *
 * A tile's menu "Remove" takes the tile out by Data's edit, as an unsaved change, as the panel's Remove does.
 * `initialPanelId` opens the panel for that tile as the view mounts (the editor's "Say it to Auto").
 *
 * Anyone who is not a manager gets the shown version and nothing else. `renderShown` draws the shown version with the
 * tile context it is given (the open page's surface, or its "nothing shown yet").
 */
import { useMemo, useState, type ReactNode } from 'react'

import { tileFactsOf, type TileFacts } from '@/components/dashboards/tiles/components-page/tile-lookup'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { CHANGE_EXAMPLE, SEND, WHAT_SHOULD_CHANGE } from '@/lib/dashboards/labels'
import type { DashboardAnswer, DashboardData } from '@/lib/dashboards/types'

import { howMadeFacts } from '../open/how-made-facts'
import { DescribeBox } from './describe-box'
import { AutoNote, Said, WorkingLine } from './draft-parts'
import { HeldElsewhere } from './held-elsewhere'
import { TilePanel } from './tile-panel'
import { UnsavedChangeView } from './unsaved-change'
import { useDashboardChanges, type DashboardChanges } from './use-dashboard-changes'

export interface ChangeBySayingProps {
  readonly answer: DashboardAnswer
  /** The latest `/data`, for the panel's line about the tile. */
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  /** The tile whose panel is open as the view mounts, or none. */
  readonly initialPanelId?: string | null
}

/** The tile the panel is about: on the shown version with its latest state, else on the change held. */
function panelFacts(props: ChangeBySayingProps, changes: DashboardChanges, id: string | null): TileFacts | null {
  if (id === null) return null
  const shown = howMadeFacts(props.answer.messages, props.data, id)
  if (shown !== null) return shown
  return changes.held === null ? null : tileFactsOf([changes.held.draft.document], id)
}

function TurnLines({ changes, panelOpen }: { changes: DashboardChanges; panelOpen: boolean }) {
  return (
    <>
      {changes.turn.running && !panelOpen && <WorkingLine doing={changes.turn.doing} />}
      {changes.failure !== null && <Said alert>{changes.failure}</Said>}
      {changes.note !== null && <AutoNote words={changes.note.words} after={changes.note.after} />}
    </>
  )
}

export function ChangeBySaying(props: ChangeBySayingProps) {
  const { answer, tile, renderShown } = props
  const changes = useDashboardChanges(answer)
  const [sentence, setSentence] = useState('')
  const [panelId, setPanelId] = useState<string | null>(props.initialPanelId ?? null)
  useUnloadGuard(changes.held !== null)
  const { remove } = changes
  const withChange = useMemo<TileContextValue>(
    () => ({ ...tile, selectedId: panelId, onChangeTile: setPanelId, onRemoveTile: remove }),
    [tile, panelId, remove],
  )
  const facts = panelFacts(props, changes, panelId)
  const send = (text: string) =>
    void changes.send(text, null).then((kind) => {
      if (kind !== 'failed') setSentence('')
    })
  return (
    <div className="flex flex-col gap-4" data-testid="change-by-saying">
      {changes.outcome !== null && <Said>{changes.outcome}</Said>}
      <HeldElsewhere here={answer.dashboard.id} />
      <DescribeBox slim label={WHAT_SHOULD_CHANGE} placeholder={CHANGE_EXAMPLE} action={SEND} running={changes.turn.running} sentence={sentence} onSentence={setSentence} onSend={send} onStop={changes.turn.stop} />
      <TurnLines changes={changes} panelOpen={facts !== null} />
      <div className="flex items-start gap-4">
        <div className="min-w-0 flex-1">
          {changes.held === null ? (
            renderShown(withChange)
          ) : (
            <UnsavedChangeView
              dashboardId={answer.dashboard.id}
              shown={answer.document}
              document={changes.held.draft.document}
              needsApproval={answer.needs_approval}
              tile={withChange}
              onDiscard={changes.discard}
              onSaved={changes.saved}
            />
          )}
        </div>
        {facts !== null && (
          <TilePanel
            facts={facts}
            running={changes.turn.running}
            doing={changes.turn.doing}
            answer={changes.panelAnswer}
            onSend={(text) => void changes.send(text, facts.label)}
            onStop={changes.turn.stop}
            onRemove={() => {
              if (panelId !== null) changes.remove(panelId)
              setPanelId(null)
            }}
            onClose={() => setPanelId(null)}
          />
        )}
      </div>
    </div>
  )
}
