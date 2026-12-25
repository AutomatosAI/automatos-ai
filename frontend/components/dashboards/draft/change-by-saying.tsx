'use client'

/**
 * PRD-300 §5.13 (US-214) and the "Tell Auto" bar (11 Dec) — an open dashboard, for a manager: changing it by saying.
 * The bar is pinned to the bottom of the dashboard (./tell-auto-dock.tsx); it replaced the box "What should change?"
 * and the panel a tile's "Change" opened. A tile's menu "Ask Auto about this tile", or "Attach a tile" and then a
 * click on a tile, attaches the tile to the next sentence. The bar's state is `tell` (./use-tell-auto.ts), held with
 * the page's other tools so that it outlives the editor.
 *
 * While the dashboard is changed by hand (`editing`), the editor is drawn in place of the dashboard and the bar stays
 * where it is, the same bar: the frame's "Ask Auto" attaches its part. A sentence sent then leaves the editor first,
 * keeping the change made by hand as the unsaved change, and starts from it; Auto's answer is drawn here, after the
 * editor, with the bar's marks. The bar's band is the editor's while it is open, and "Attach a tile" is not offered:
 * each part's frame has its own "Ask Auto".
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
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { componentOf, isTile } from '@/lib/dashboards/document'
import { DRAFT_BAND, SAVE_VERSION } from '@/lib/dashboards/labels'
import { NEWER_WHILE_EDITING } from '@/lib/dashboards/labels-in-place'
import {
  DISCARD_CHANGES_LINE,
  DISCARD_CHANGES_TITLE,
  MANAGER_APPROVES,
  keptChanges,
} from '@/lib/dashboards/labels-tell-auto'
import type { DashboardAnswer, DashboardData } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { ReplaceHeldDialog } from '../chat-card/replace-held-dialog'
import { barView, drawnMessages, type BarView } from './bar-view'
import { DockBand } from './dock-band'
import { Said } from './draft-parts'
import { exampleChips } from './example-chips'
import { tileLabelOf } from './exchanges'
import { HeldElsewhere } from './held-elsewhere'
import { TellAutoDock } from './tell-auto-dock'
import { SaveRow, useSaveVersion } from './unsaved-change'
import { useConnectedDatasources, useConnectedSources } from './use-connected-apps'
import { useDraftFigures, type DraftFigures } from './use-draft-figures'
import { useMadeFrom } from './use-made-from'
import { baseVersionOf, type HandChange, type TellAuto } from './use-tell-auto'
import { WorkingSurface } from './working-surface'

/**
 * The dashboard being changed by hand: the editor, the change made by hand with the version it was made from (null
 * while there is none), and how to leave it.
 */
export interface ChangingByHand {
  readonly editor: ReactNode
  readonly hand: HandChange | null
  readonly leave: () => void
}

export interface ChangeBySayingProps {
  readonly answer: DashboardAnswer
  /** The latest `/data`. */
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  /** The bar's state. */
  readonly tell: TellAuto
  /** The dashboard is being changed by hand, or null. */
  readonly editing?: ChangingByHand | null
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
  const saving = useSaveVersion(answer.dashboard.id, tell.saved, baseVersionOf(tell.held, answer))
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
        aiDrafted={tell.held.chatId !== null}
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
  const drawn = figures.answer?.messages ?? null
  const { open } = tell.sentences
  const { leaving } = view.openDiff
  const before = answer.messages[0] ?? null
  // The same messages from one key typed in the bar to the next: new ones would draw every tile again.
  const messages = useMemo(() => (drawn === null ? null : drawnMessages(drawn, open, leaving, before)), [drawn, open, leaving, before])
  if (figures.refused !== null) return <Said alert>{figures.refused}</Said>
  if (messages === null) return <DraftingTiles />
  return <DashboardSurface messages={messages} tile={value} />
}

/** Sends a sentence: while the dashboard is changed by hand, it leaves the editor first, keeping the change made by hand. */
function sendOf(tell: TellAuto, editing: ChangingByHand | null) {
  if (editing === null) return (sentence: string) => tell.send(sentence)
  return (sentence: string) => tell.send(sentence, editing.hand, editing.leave)
}

export function ChangeBySaying(props: ChangeBySayingProps) {
  const { answer, tile, renderShown, tell } = props
  const editing = props.editing ?? null
  const { sentences, attached, held } = tell
  useUnloadGuard(held !== null)
  const document = editing?.hand?.document ?? held?.draft.document ?? answer.document
  const figures = useDraftFigures(held?.draft.document ?? null, answer.dashboard.id)
  const heldDocument = held?.draft.document ?? null
  const { open, card } = sentences
  // The version the held change was made from (the one shown now, unless someone saved since), laid out by width as
  // the editor lays it out: taking rows apart is never a change the bar counts.
  const madeFrom = useMadeFrom(answer.dashboard.id, held?.baseVersion, answer.shown_version, answer.document)
  const base = madeFrom.document
  const shown = useMemo(() => (base === null ? null : flattenRows(base).message), [base])
  const view = useMemo(() => barView({ shown, held: heldDocument, open, card }), [shown, heldDocument, open, card])
  // Opening the editor ends "Attach a tile": the editor's frames have their own "Ask Auto".
  const changingByHand = editing !== null
  const { setPicking, retain } = attached
  useEffect(() => {
    if (changingByHand) setPicking(false)
  }, [changingByHand, setPicking])
  // A tile attached lasts as long as the tile does, however it goes: the tile's menu, its frame, Auto's answer, Undo.
  useEffect(() => {
    if (document !== null) retain((id) => componentOf(document, id) !== undefined)
  }, [document, retain])
  const value = useBarTile(tile, tell, view)
  const apps = useConnectedSources().data ?? []
  const datasources = useConnectedDatasources().data ?? []
  return (
    <div className="flex flex-col gap-4" data-testid="change-by-saying">
      {tell.outcome !== null && <Said>{tell.outcome}</Said>}
      <HeldElsewhere here={answer.dashboard.id} />
      {tell.refused !== null && <Said alert>{tell.refused}</Said>}
      {madeFrom.newer && editing === null && <Said alert>{NEWER_WHILE_EDITING}</Said>}
      {editing !== null ? (
        editing.editor
      ) : (
        <WorkingSurface changing={view.wholeChanging}>
          {held === null ? renderShown(value) : <HeldSurface figures={figures} tell={tell} answer={answer} view={view} value={value} />}
        </WorkingSurface>
      )}
      <TellAutoDock
        sentences={sentences}
        attached={attached}
        labelOf={(id) => tileLabelOf(document, id)}
        chips={exampleChips(document, attached.ids, apps, datasources)}
        legend={view.legend}
        canAttach={editing === null && document !== null && document.createSurface.components.some(isTile)}
        onSend={sendOf(tell, editing)}
        above={editing === null && <SaveDock answer={answer} tell={tell} figures={figures} kept={view.kept} />}
      />
      <ReplaceHeldDialog open={tell.replacing.open} onKeep={tell.replacing.keep} onReplace={tell.replacing.replace} />
    </div>
  )
}
