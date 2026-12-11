'use client'

/**
 * PRD-300 §5.13 (US-215) — changing a dashboard by hand: the dashboard as changed beside the editor.
 *
 * The editor starts from the change already held for this dashboard (one Auto drafted, not saved), else from the
 * shown version, and changes a copy by Data's pure edits. Nothing is stored until it is saved. Until something
 * differs from the shown version, the page draws the shown version with the open part outlined; from the first
 * change it draws the copy through Draft's `UnsavedChangeView`: the band, the parts that differ marked "Changed, not
 * saved", the open part outlined, and "Save this version" with its note and, where the read says so, the sentence
 * that another manager must approve it. A change by hand reads no new source, so it is drawn with the shown
 * version's latest figures and the draft route is not asked.
 *
 * A tile's menu works on the copy too: "Change" opens its fields, "Remove" removes it. Cancel (and Discard) drop the
 * change after asking, when something was changed. "Say it to Auto" leaves the change on the page as an unsaved
 * change (when there is one) and opens the panel for that tile.
 */
import { useMemo, useState, type ReactNode } from 'react'

import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { useWorkspace } from '@/components/workspace-provider'
import { useDraftStore, useHeldDraft } from '@/lib/dashboards/draft-store'
import { removePart } from '@/lib/dashboards/edit'
import { dataOfAnswer } from '@/lib/dashboards/requests'
import type { DashboardAnswer, DashboardData, PageMessage } from '@/lib/dashboards/types'

import { UnsavedChangeView } from '../draft/unsaved-change'
import { useHolding } from '../draft/use-holding'
import { AddPart } from './add-part'
import { DropChangeDialog } from './drop-change-dialog'
import { EditorList } from './editor-list'
import { figuresFor, sameDocument } from './editor-model'
import { EditorPanel } from './editor-panel'
import { useDashboardEditor } from './use-dashboard-editor'

export interface DashboardEditorProps {
  readonly answer: DashboardAnswer
  readonly data: DashboardData | undefined
  /** Where the editor starts: the change held for this dashboard, else the shown version. */
  readonly base: PageMessage
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  readonly onClose: () => void
  /** A version was saved: `sentence` is the outcome to say. */
  readonly onSaved: (sentence: string) => void
  /** Opens the panel for changing one tile by saying. */
  readonly onSayToAuto: (componentId: string) => void
}

/** Holding the change: putting it in Data's store for this dashboard, and clearing it once saved. */
function useHeldChange(answer: DashboardAnswer) {
  const workspaceId = useWorkspace().workspace?.id
  const held = useHeldDraft(workspaceId)
  const here = held !== null && held.draft.dashboard_id === answer.dashboard.id ? held : null
  const holding = useHolding(workspaceId)
  const clear = useDraftStore((state) => state.clear)
  const { title, described_as, id } = answer.dashboard
  const keep = (document: PageMessage) => holding.put({ title, described_as, document, dashboard_id: id }, here?.chatId ?? null)
  return { here, keep, clear: () => (here === null ? undefined : clear()) }
}

export function DashboardEditor(props: DashboardEditorProps) {
  const { answer, data, base, tile, renderShown, onClose, onSaved, onSayToAuto } = props
  const editor = useDashboardEditor(base)
  const held = useHeldChange(answer)
  const [asking, setAsking] = useState(false)
  useUnloadGuard(editor.changed)
  const { apply, select, selected } = editor
  const editing = useMemo<TileContextValue>(
    () => ({ ...tile, selectedId: selected, onChangeTile: select, onRemoveTile: (id) => apply((doc) => removePart(doc, id)) }),
    [tile, selected, select, apply],
  )
  const unsaved = held.here !== null || !sameDocument(editor.working, answer.document)
  const latest = data?.messages[0] ?? dataOfAnswer(answer)?.messages[0] ?? null
  const cancel = () => (editor.changed ? setAsking(true) : onClose())
  const sayToAuto = (id: string) => {
    if (editor.changed) held.keep(editor.working)
    onSayToAuto(id)
  }
  const saved = (sentence: string) => {
    held.clear()
    onSaved(sentence)
  }
  return (
    <div className="flex items-start gap-4">
      <div className="min-w-0 flex-1">
        {unsaved ? (
          <UnsavedChangeView
            dashboardId={answer.dashboard.id}
            shown={answer.document}
            document={editor.working}
            needsApproval={answer.needs_approval}
            tile={editing}
            figures={figuresFor(answer.document, editor.working, latest)}
            onDiscard={cancel}
            onSaved={saved}
          />
        ) : (
          renderShown(editing)
        )}
      </div>
      <EditorPanel refused={editor.refused} onCancel={cancel}>
        <EditorList message={editor.working} feeds={data?.feeds ?? answer.feeds} selected={selected} apply={apply}
          onToggle={editor.toggle} onSayToAuto={sayToAuto} />
        <AddPart apply={apply} />
      </EditorPanel>
      <DropChangeDialog open={asking} onOpenChange={setAsking} onDrop={onClose} />
    </div>
  )
}
