'use client'

/**
 * PRD-300 §5.13 (US-215), D23 and D24 — changing a dashboard by hand, in place: "Change this dashboard" turns the
 * dashboard itself editable, as the Command Center's Customize does its widgets.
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
 * Above the dashboard, a strip says it is being changed, with Cancel; under it, "Add to this dashboard". Cancel (and
 * Discard) drop the change after asking, when something was changed. "Ask Auto" on a part calls `onAskAuto` with the
 * part's id: the "Tell Auto" bar, which stays under the editor, attaches it. The editor says its change made by hand to
 * `onHandChange` (null while nothing was changed, and once it closes): a sentence sent to the bar while editing keeps
 * that change as the unsaved change and starts from it (../edit/managed-dashboard.tsx).
 */
import { useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { useWorkspace } from '@/components/workspace-provider'
import { useDraftStore, useHeldDraft } from '@/lib/dashboards/draft-store'
import { removePart } from '@/lib/dashboards/edit'
import { CANCEL, EDITOR_HINT, EDITOR_TITLE } from '@/lib/dashboards/labels'
import { EDITING_HINT } from '@/lib/dashboards/labels-in-place'
import { dataOfAnswer } from '@/lib/dashboards/requests'
import type { DashboardAnswer, DashboardData, PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { UnsavedChangeView } from '../draft/unsaved-change'
import { BAR_BUTTON } from '../open/bar-button'
import { AddPart } from './add-part'
import { DropChangeDialog } from './drop-change-dialog'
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
  /** The change made by hand, as it is now: null while nothing was changed, and once the editor closes. */
  readonly onHandChange: (hand: PageMessage | null) => void
}

/** The change held for this dashboard in Data's store, and clearing it once saved. */
function useHeldChange(answer: DashboardAnswer) {
  const held = useHeldDraft(useWorkspace().workspace?.id)
  const here = held !== null && held.draft.dashboard_id === answer.dashboard.id ? held : null
  const clear = useDraftStore((state) => state.clear)
  return { here, clear: () => (here === null ? undefined : clear()) }
}

/** Says the change made by hand to `onHandChange` as it changes, and that there is none once the editor closes. */
function useSayHand(hand: PageMessage | null, onHandChange: (hand: PageMessage | null) => void) {
  useEffect(() => onHandChange(hand), [hand, onHandChange])
  useEffect(() => () => onHandChange(null), [onHandChange])
}

/** Says the dashboard is being changed, how, and Cancel. */
function EditingStrip({ kept, onCancel }: { kept: string | null; onCancel: () => void }) {
  return (
    <div role="region" aria-label={EDITOR_TITLE}
      className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-dashed border-primary/40 bg-card px-4 py-2.5">
      <div className="flex min-w-0 flex-1 flex-col gap-0.5 text-[13px]">
        <p className="text-foreground">{EDITOR_HINT}</p>
        <p className="text-muted-foreground">{EDITING_HINT}</p>
        {kept !== null && <p className="text-muted-foreground" data-testid="rows-kept">{kept}</p>}
      </div>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onCancel}>
        {CANCEL}
      </Button>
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
  const [asking, setAsking] = useState(false)
  useUnloadGuard(editor.changed)
  useSayHand(editor.changed ? editor.working : null, props.onHandChange)
  const shown = useMemo(() => (answer.document === null ? null : flattenRows(answer.document).message), [answer.document])
  const inPlace = useInPlaceState({ editor, feeds: data?.feeds ?? answer.feeds, onAskAuto })
  const open = inPlace.value.more
  const editing = useMemo<TileContextValue>(() => ({ ...tile, selectedId: open }), [tile, open])
  const unsaved = held.here !== null || !sameDocument(editor.working, shown)
  const latest = data?.messages[0] ?? dataOfAnswer(answer)?.messages[0] ?? null
  const figures = figuresFor(shown, editor.working, latest)
  const cancel = () => (editor.changed ? setAsking(true) : onClose())
  const saved = (sentence: string) => {
    held.clear()
    onSaved(sentence)
  }
  return (
    <InPlaceProvider value={inPlace.value}>
      <div className="flex flex-col gap-4" data-testid="dashboard-editor">
        <EditingStrip kept={editor.kept} onCancel={cancel} />
        {unsaved ? (
          <UnsavedChangeView dashboardId={answer.dashboard.id} shown={shown} document={editor.working} needsApproval={answer.needs_approval}
            tile={editing} figures={figures} onDiscard={cancel} onSaved={saved} />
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
  )
}
