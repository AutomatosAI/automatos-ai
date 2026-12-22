'use client'

/**
 * PRD-300 §5.13 (US-214, US-215, US-217) and the page at rest (owner's decision of 12 Dec 2026) — an open dashboard
 * under its title, for a manager: the outcome of the last save, approval or going back; the notice of a change that
 * waits; then the dashboard, at rest or edited; the history and a comparison when opened. What each control opens is
 * `DashboardTools` (./use-dashboard-tools.ts); whether the dashboard is edited is `EditMode` (../open/use-edit-mode.ts).
 *
 * At rest the dashboard is only its tiles: no frame and no Tell Auto bar. A tile's menu "Ask Auto about this tile"
 * starts editing with the tile attached, and its Remove takes the tile out as an unsaved change, which is edited too.
 *
 * Edited, the dashboard is changing by saying (the Tell Auto bar pinned to the bottom, an unsaved change in place)
 * with, while it is open, the editor (changing by hand, in place: the dashboard itself editable, D24) drawn in place of
 * the dashboard above the same bar. The editor and the bar are joined here: the frame's "Ask Auto" attaches its part to
 * the bar (`attachTile`, the one way a tile is asked about), the editor says its change made by hand (`hand`), and a
 * sentence sent while editing leaves the editor keeping that change as the unsaved change, then starts from it. A
 * version saved from the editor or from the bar's band ends editing and clears the bar's sentences; Discard, from
 * either, drops the change and ends editing. A sentence or a Remove that would replace a draft held for another
 * dashboard asks first (`tell.replacing`: asked by the bar's view while editing, and at rest by the tiles' view, where
 * editing starts only once the tile is out).
 */
import { useMemo, useRef, type ReactNode } from 'react'

import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import type { DashboardAnswer, DashboardData, PageMessage } from '@/lib/dashboards/types'

import { ReplaceHeldDialog } from '../chat-card/replace-held-dialog'
import { ChangeBySaying } from '../draft/change-by-saying'
import { Said } from '../draft/draft-parts'
import type { TellAuto } from '../draft/use-tell-auto'
import { CompareDialog } from '../history/compare-dialog'
import { HistorySheet } from '../history/history-sheet'
import { WaitingNotices } from '../history/waiting-notices'
import type { EditMode } from '../open/use-edit-mode'
import { DashboardEditor } from './dashboard-editor'
import type { DashboardTools } from './use-dashboard-tools'

export interface ManagedDashboardProps {
  readonly answer: DashboardAnswer
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly renderShown: (tile: TileContextValue) => ReactNode
  readonly tools: DashboardTools
  readonly edit: EditMode
}

interface JoinedEditorProps {
  readonly answer: DashboardAnswer
  readonly data: DashboardData | undefined
  readonly tile: TileContextValue
  readonly tell: TellAuto
  readonly edit: EditMode
  readonly base: PageMessage
  readonly onSaved: (sentence: string) => void
}

/** The editor, joined to the bar: its parts' "Ask Auto" attach them, the tiles attached are outlined. */
function JoinedEditor({ answer, data, tile, tell, edit, base, onSaved }: JoinedEditorProps) {
  const ids = tell.attached.ids
  const attaching = useMemo<TileContextValue>(() => ({ ...tile, attachedIds: new Set(ids) }), [tile, ids])
  return (
    <DashboardEditor answer={answer} data={data} base={base} tile={attaching} onClose={edit.leave}
      onSaved={onSaved} onAskAuto={tell.attachTile} onHandChange={edit.setHand} />
  )
}

/** The bar's state as editing uses it: a save from its band ends editing, and its Discard drops the change and ends it. */
function editingTell(tell: TellAuto, edit: EditMode): TellAuto {
  return {
    ...tell,
    saved: (sentence) => {
      tell.saved(sentence)
      edit.end()
    },
    discard: edit.leave,
  }
}

function AtRest({ tile, renderShown, tell, edit }: Pick<ManagedDashboardProps, 'tile' | 'renderShown' | 'edit'> & { tell: TellAuto }) {
  // The latest editing is read, so the tiles are told the same two handlers on every render.
  const latest = useRef(edit)
  latest.current = edit
  const handlers = useMemo(
    () => ({ ask: (id: string) => latest.current.askAuto(id), remove: (id: string) => latest.current.remove(id) }),
    [],
  )
  const resting = useMemo<TileContextValue>(() => ({ ...tile, onAskAuto: handlers.ask, onRemoveTile: handlers.remove }), [tile, handlers])
  return (
    <>
      {tell.outcome !== null && <Said>{tell.outcome}</Said>}
      {renderShown(resting)}
      {/* A tile's Remove at rest asks here when it would replace a draft held elsewhere; editing starts once it is out. */}
      <ReplaceHeldDialog open={tell.replacing.open} onKeep={tell.replacing.keep} onReplace={tell.replacing.replace} />
    </>
  )
}

export function ManagedDashboard({ answer, data, tile, renderShown, tools, edit }: ManagedDashboardProps) {
  const say = (sentence: string) => {
    tools.say(sentence)
    edit.end()
  }
  // A version saved from the editor clears the bar's sentences, as a save from the bar does.
  const savedByHand = (sentence: string) => {
    tools.tell.discard()
    say(sentence)
  }
  const tell = editingTell(tools.tell, edit)
  const editing =
    tools.editing === null
      ? null
      : {
          editor: <JoinedEditor answer={answer} data={data} tile={tile} tell={tell} edit={edit} base={tools.editing} onSaved={savedByHand} />,
          hand: edit.hand,
          leave: tools.stopEditing,
        }
  return (
    <>
      {tools.outcome !== null && <Said>{tools.outcome}</Said>}
      <WaitingNotices answer={answer} onCompare={() => tools.compare('waiting')} onDecided={say} />
      {edit.on ? (
        <ChangeBySaying answer={answer} data={data} tile={tile} renderShown={renderShown} tell={tell} editing={editing} />
      ) : (
        <AtRest tile={tile} renderShown={renderShown} tell={tools.tell} edit={edit} />
      )}
      <HistorySheet
        open={tools.history}
        dashboard={answer.dashboard}
        needsApproval={answer.needs_approval}
        onOpenChange={tools.setHistory}
        onCompare={tools.compare}
        onRestored={say}
      />
      {tools.comparing !== null && <CompareDialog dashboardId={answer.dashboard.id} against={tools.comparing} onClose={tools.closeCompare} />}
    </>
  )
}
