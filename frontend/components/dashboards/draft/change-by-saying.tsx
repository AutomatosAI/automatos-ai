'use client'

/**
 * PRD-300 §5.13 (US-214) and the "Tell Auto" bar (11 Dec) — an open dashboard, for a manager: changing it by saying.
 * The bar is pinned to the bottom of the dashboard (./tell-auto-dock.tsx); it replaced the box "What should change?"
 * and the panel a tile's "Change" opened. A tile's menu "Ask Auto about this tile", or "Attach a tile" and then a
 * click on a tile, attaches the tile to the next sentence.
 *
 * The change that comes back is drawn in place of the shown version with the figures the browser reads for it
 * (`POST /api/dashboards/draft` with the dashboard's id), each tile marked by what the sentence did (./bar-view.ts),
 * the leaving ones faded in their old places until Keep or Undo. Kept changes are marked not saved, and the band
 * (Save this version, with its note and the approval sentence; Discard, which asks first) docks right above the bar.
 * A tile's menu "Remove" takes the tile out by Data's edit, as a change kept like any other.
 *
 * Anyone who is not a manager gets the shown version and nothing else. `renderShown` draws the shown version with the
 * tile context it is given (the open page's surface, or its "nothing shown yet").
 */
import { useMemo, useRef, useState, type ReactNode } from 'react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { isTile } from '@/lib/dashboards/document'
import {
  DISCARD_CHANGES_LINE,
  DISCARD_CHANGES_TITLE,
  DRAFT_BAND,
  MANAGER_APPROVES,
  SAVE_VERSION,
  keptChanges,
} from '@/lib/dashboards/labels'
import type { DashboardAnswer, DashboardData } from '@/lib/dashboards/types'

import { barView, drawnMessages, type BarView } from './bar-view'
import { DockBand } from './dock-band'
import { Said } from './draft-parts'
import { exampleChips } from './example-chips'
import { tileLabelOf } from './exchanges'
import { HeldElsewhere } from './held-elsewhere'
import { TellAutoDock } from './tell-auto-dock'
import { SaveRow, useSaveVersion } from './unsaved-change'
import { useConnectedSources } from './use-connected-apps'
import { useDraftFigures, type DraftFigures } from './use-draft-figures'
import { useTellAuto, type TellAuto } from './use-tell-auto'
import { WorkingSurface } from './working-surface'

export interface ChangeBySayingProps {
  readonly answer: DashboardAnswer
  /** The latest `/data`. */
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  /** The tile attached to the bar as the view mounts (the editor's "Ask Auto"), or none. */
  readonly askAboutId?: string | null
}

/** What the tiles are told: the bar's marks and attachments, Ask Auto, Remove, and a tile to pick while attaching. */
function useBarTile(tile: TileContextValue, tell: TellAuto, view: BarView): TileContextValue {
  const latest = useRef(tell)
  latest.current = tell
  const handlers = useMemo(
    () => ({ ask: (id: string) => latest.current.attachTile(id), remove: (id: string) => latest.current.remove(id) }),
    [],
  )
  const { ids, picking } = tell.attached
  return useMemo<TileContextValue>(
    () => ({
      ...tile,
      marks: view.marks,
      attachedIds: new Set(ids),
      onAskAuto: handlers.ask,
      onRemoveTile: handlers.remove,
      onPickTile: picking ? handlers.ask : undefined,
    }),
    [tile, view.marks, ids, picking, handlers],
  )
}

function SaveDock({ answer, tell, figures, kept }: { answer: DashboardAnswer; tell: TellAuto; figures: DraftFigures; kept: number }) {
  const [asking, setAsking] = useState(false)
  const saving = useSaveVersion(answer.dashboard.id, tell.saved)
  const document = figures.answer?.document ?? null
  if (tell.held === null || (tell.sentences.open !== null && kept === 0)) return null
  return (
    <>
      {asking && document !== null && (
        <SaveRow document={document} needsApproval={answer.needs_approval} saving={saving.saving} onCancel={() => setAsking(false)} onSave={(doc, note) => void saving.run(doc, note)} />
      )}
      {saving.refused !== null && <Said alert>{saving.refused}</Said>}
      <DockBand
        words={kept > 0 ? keptChanges(kept) : DRAFT_BAND}
        line={answer.needs_approval ? MANAGER_APPROVES : null}
        save={figures.refused === null ? SAVE_VERSION : null}
        saving={document === null || saving.saving}
        discardTitle={DISCARD_CHANGES_TITLE}
        discardLine={DISCARD_CHANGES_LINE}
        onDiscard={tell.discard}
        onSave={() => {
          tell.sentences.keep(false)
          setAsking(true)
        }}
      />
    </>
  )
}

function HeldSurface({ figures, tell, answer, view, value }: { figures: DraftFigures; tell: TellAuto; answer: DashboardAnswer; view: BarView; value: TileContextValue }) {
  const drawn = figures.answer
  if (figures.refused !== null) return <Said alert>{figures.refused}</Said>
  if (drawn === null) return <DraftingTiles />
  const messages = drawnMessages(drawn.messages, tell.sentences.open, view.openDiff.leaving, answer.messages[0] ?? null)
  return <DashboardSurface messages={messages} tile={value} />
}

export function ChangeBySaying(props: ChangeBySayingProps) {
  const { answer, tile, renderShown } = props
  const tell = useTellAuto(answer, props.askAboutId ?? null)
  const { sentences, attached, held } = tell
  useUnloadGuard(held !== null)
  const document = held?.draft.document ?? answer.document
  const figures = useDraftFigures(held?.draft.document ?? null, answer.dashboard.id)
  const heldDocument = held?.draft.document ?? null
  const { open, card } = sentences
  const view = useMemo(() => barView({ shown: answer.document, held: heldDocument, open, card }), [answer.document, heldDocument, open, card])
  const value = useBarTile(tile, tell, view)
  const apps = useConnectedSources().data ?? []
  return (
    <div className="flex flex-col gap-4" data-testid="change-by-saying">
      {tell.outcome !== null && <Said>{tell.outcome}</Said>}
      <HeldElsewhere here={answer.dashboard.id} />
      {tell.refused !== null && <Said alert>{tell.refused}</Said>}
      <WorkingSurface changing={view.wholeChanging}>
        {held === null ? renderShown(value) : <HeldSurface figures={figures} tell={tell} answer={answer} view={view} value={value} />}
      </WorkingSurface>
      <TellAutoDock
        sentences={sentences}
        attached={attached}
        labelOf={(id) => tileLabelOf(document, id)}
        chips={exampleChips(document, attached.ids, apps)}
        legend={view.legend}
        canAttach={document !== null && document.createSurface.components.some(isTile)}
        onSend={tell.send}
        above={<SaveDock answer={answer} tell={tell} figures={figures} kept={view.kept} />}
      />
    </div>
  )
}
