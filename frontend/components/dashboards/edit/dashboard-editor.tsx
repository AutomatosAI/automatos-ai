'use client'

/**
 * PRD-300 §5.13 (US-215), D23 and D24 — changing a dashboard by hand, in place: Edit, beside the dashboard's title,
 * turns the dashboard itself editable, as the Command Center's Customize does its widgets.
 *
 * The editor starts from the change already held for this dashboard (one Auto drafted, not saved), else from the
 * shown version, laid out by width (`flattenRows`), and changes a copy by Data's pure edits. Nothing is stored until it
 * is saved. The copy is drawn on the dashboard's own grid with each part in its edit frame (./part-frame.tsx: drag,
 * width, a chart's kind, Remove, More, Ask Auto) and each title changed by clicking it (./inline-title.tsx).
 *
 * Laying the copy out by width is not a change: it is compared with the shown version laid out the same way. Until
 * something differs, the copy is drawn with the shown version's latest figures and no band. From the first change it
 * is drawn through Draft's `UnsavedChangeView`: the band, the parts that differ marked "Changed, not saved", and "Save
 * this version" with its note and, where the read says so, the sentence that another manager must approve it. A
 * change by hand reads no new source, so the draft route is not asked.
 *
 * Above the dashboard, a strip says it is being changed; under it, "Add to this dashboard". The page's Done (beside the
 * title, ../open/title-actions.tsx) ends editing; the band's Discard drops the change after asking, when anything is
 * not saved (changed here, or a change held for this dashboard), then calls `onClose`, which ends editing (owner's
 * decision of 12 Dec 2026). "Ask Auto" on a part calls `onAskAuto` with the part's id: the "Tell Auto" bar, which stays
 * under the editor, attaches it. The editor says its change made by hand to
 * `onHandChange` (null while nothing was changed, and once it closes): a sentence sent to the bar while editing keeps
 * that change as the unsaved change and starts from it (../edit/managed-dashboard.tsx).
 *
 * The editor keeps the version it started from (the held change's, else the one shown when Edit was pressed): what
 * differs is marked against that version, and a save names it, so a version someone saves while this one is edited is
 * never shown here as the person's own change, nor saved over (the server refuses it, and the editor says so at once).
 * Leaving the page with a change made by hand asks first (./editor-leave-guard.tsx).
 */
import { useEffect, useMemo, useState } from 'react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useWorkspace } from '@/components/workspace-provider'
import { useDraftStore, useHeldDraft } from '@/lib/dashboards/draft-store'
import { removePart } from '@/lib/dashboards/edit'
import { EDITOR_HINT, EDITOR_TITLE } from '@/lib/dashboards/labels'
import { EDITING_HINT, NEWER_WHILE_EDITING } from '@/lib/dashboards/labels-in-place'
import { dataOfAnswer } from '@/lib/dashboards/requests'
import type { DashboardAnswer, DashboardData, PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { Said } from '../draft/draft-parts'
import { UnsavedChangeView } from '../draft/unsaved-change'
import { useMadeFrom } from '../draft/use-made-from'
import type { HandChange } from '../draft/use-tell-auto'
import { AddPart } from './add-part'
import { DropChangeDialog } from './drop-change-dialog'
import { EditorLeaveGuard } from './editor-leave-guard'
import { figuresFor, sameDocument } from './editor-model'
import { InPlaceProvider } from './in-place-provider'
import { MoreSheet } from './part-more'
import { RefusedNote } from './refused-note'
import { RemoveSectionDialog } from './remove-section-dialog'
import { useDashboardEditor, type DashboardEditorState } from './use-dashboard-editor'
import { useInPlaceState } from './use-in-place'

/** Where an add at the end of the dashboard is said to be refused: never a part's id, which has no colon. */
const AT_THE_END = ':end'

export interface DashboardEditorProps {
  readonly answer: DashboardAnswer
  readonly data: DashboardData | undefined
  /** Where the editor starts: the change held for this dashboard, else the shown version. */
  readonly base: PageMessage
  readonly tile: TileContextValue
  readonly onClose: () => void
  /** A version was saved: `sentence` is the outcome to say. */
  readonly onSaved: (sentence: string) => void
  /** "Ask Auto" on a part: hands the part's id to the "Tell Auto" bar. */
  readonly onAskAuto: (partId: string) => void
  /**
   * The change made by hand, as it is now, with the version the editor started from: null while nothing was changed,
   * and once the editor closes.
   */
  readonly onHandChange: (hand: HandChange | null) => void
}

/** The change held for this dashboard in Data's store, and clearing it once saved. */
function useHeldChange(answer: DashboardAnswer) {
  const held = useHeldDraft(useWorkspace().workspace?.id)
  const here = held !== null && held.draft.dashboard_id === answer.dashboard.id ? held : null
  const clear = useDraftStore((state) => state.clear)
  return { here, clear: () => (here === null ? undefined : clear()) }
}

/** The version the editor started from and its document, kept for as long as it is open (module docstring). */
function useStartedFrom(answer: DashboardAnswer, heldBase: string | null | undefined) {
  const [started] = useState(() => ({ version: heldBase ?? answer.shown_version, document: answer.document, then: answer.shown_version }))
  // A held change made from an older version is marked against that version, never against the one shown now.
  const madeFrom = useMadeFrom(answer.dashboard.id, started.version, started.then, started.document).document
  const shown = useMemo(() => (madeFrom === null ? null : flattenRows(madeFrom).message), [madeFrom])
  const newer = started.version !== null && answer.shown_version !== null && answer.shown_version !== started.version
  return { version: started.version, shown, newer }
}

/** Says the change made by hand to `onHandChange` as it changes, and that there is none once the editor closes. */
function useSayHand(document: PageMessage | null, baseVersion: string | null, onHandChange: (hand: HandChange | null) => void) {
  const hand = useMemo<HandChange | null>(() => (document === null ? null : { document, baseVersion }), [document, baseVersion])
  useEffect(() => onHandChange(hand), [hand, onHandChange])
  useEffect(() => () => onHandChange(null), [onHandChange])
}

/** Says the dashboard is being changed, and how; the page's Done ends it. */
function EditingStrip({ kept }: { kept: string | null }) {
  return (
    <div role="region" aria-label={EDITOR_TITLE}
      className="flex flex-col gap-0.5 rounded-xl border border-dashed border-primary/40 bg-card px-4 py-2.5 text-[13px]">
      <p className="text-foreground">{EDITOR_HINT}</p>
      <p className="text-muted-foreground">{EDITING_HINT}</p>
      {kept !== null && <p className="text-muted-foreground" data-testid="rows-kept">{kept}</p>}
    </div>
  )
}

/** "Add to this dashboard", under it, with the sentence of an add that was refused. */
function AddAtTheEnd({ editor }: { editor: DashboardEditorState }) {
  return (
    <div className="flex flex-col gap-2 rounded-xl border border-dashed border-border px-4 py-3">
      <AddPart apply={(edit) => editor.apply(edit, AT_THE_END)} />
      <RefusedNote refused={editor.refused} at={AT_THE_END} testId="add-refused" />
    </div>
  )
}

export function DashboardEditor(props: DashboardEditorProps) {
  const { answer, data, base, tile, onClose, onSaved, onAskAuto } = props
  const editor = useDashboardEditor(base)
  const held = useHeldChange(answer)
  const started = useStartedFrom(answer, held.here?.baseVersion)
  const [asking, setAsking] = useState(false)
  useSayHand(editor.changed ? editor.working : null, started.version, props.onHandChange)
  const shown = started.shown
  const inPlace = useInPlaceState({ editor, feeds: data?.feeds ?? answer.feeds, onAskAuto })
  const open = inPlace.value.more
  const editing = useMemo<TileContextValue>(() => ({ ...tile, selectedId: open }), [tile, open])
  const unsaved = held.here !== null || !sameDocument(editor.working, shown)
  const latest = data?.messages[0] ?? dataOfAnswer(answer)?.messages[0] ?? null
  const figures = figuresFor(shown, editor.working, latest)
  // Discard ends editing and drops whatever is not saved, so it asks first whenever anything is.
  const discard = () => (editor.changed || unsaved ? setAsking(true) : onClose())
  const saved = (sentence: string) => {
    held.clear()
    onSaved(sentence)
  }
  return (
    <EditorLeaveGuard dashboardId={answer.dashboard.id} title={answer.dashboard.title} dirty={editor.changed} document={editor.working}
      baseVersion={started.version} onSaved={saved} onDiscard={onClose}>
      <InPlaceProvider value={inPlace.value}>
        <div className="flex flex-col gap-4" data-testid="dashboard-editor">
          <EditingStrip kept={editor.kept} />
          {started.newer && <Said alert>{NEWER_WHILE_EDITING}</Said>}
          {unsaved ? (
            <UnsavedChangeView dashboardId={answer.dashboard.id} shown={shown} baseVersion={started.version} document={editor.working}
              needsApproval={answer.needs_approval} tile={editing} figures={figures} onDiscard={discard} onSaved={saved} />
          ) : (
            <DashboardSurface messages={[editor.working]} data={figures ?? null} tile={editing} />
          )}
          <AddAtTheEnd editor={editor} />
          <MoreSheet />
        </div>
        <RemoveSectionDialog message={editor.working} id={inPlace.removing} onClose={inPlace.stopRemoving}
          onRemove={(id) => editor.apply((doc) => removePart(doc, id), id)} />
        <DropChangeDialog open={asking} onOpenChange={setAsking} onDrop={onClose} />
      </InPlaceProvider>
    </EditorLeaveGuard>
  )
}
