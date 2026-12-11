'use client'

/**
 * PRD-300 §5.13 (US-215) — the editor's list: every part of the dashboard in order, a row with its tiles under it,
 * each with its name and kind ("Row 1", "a row of four"; a tile's label, "Stat") and Move up, Move down and Remove.
 * A part with fields (a tile, a heading, a paragraph) opens from its name; the open part is outlined, in the list and
 * on the page. The page editor's rows do not drag, so these do not either.
 */
import { ArrowDown, ArrowUp, Trash2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { isTile } from '@/lib/dashboards/document'
import { moveDown, moveUp, removePart } from '@/lib/dashboards/edit'
import { MOVE_DOWN, MOVE_UP, REMOVE } from '@/lib/dashboards/labels'
import type { FeedStates, PageMessage } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { editorRows, type EditorRow } from './editor-model'
import { PartFields } from './part-fields'
import type { Edit } from './use-dashboard-editor'

const WORDS_PARTS: ReadonlySet<string> = new Set(['Heading', 'Text'])

export interface EditorListProps {
  readonly message: PageMessage
  readonly feeds: FeedStates
  readonly selected: string | null
  readonly apply: (edit: Edit) => void
  readonly onToggle: (id: string) => void
  readonly onSayToAuto: (componentId: string) => void
}

function opens(row: EditorRow): boolean {
  return isTile(row.component) || WORDS_PARTS.has(row.component.component)
}

function RowName({ row, open, onToggle }: { row: EditorRow; open: boolean; onToggle: (id: string) => void }) {
  const words = (
    <>
      {row.name} <span className="font-mono text-[10.5px] font-normal text-muted-foreground">{row.kind}</span>
    </>
  )
  if (!opens(row)) return <span className="min-w-[180px] flex-1 text-[13px] font-medium">{words}</span>
  return (
    <button type="button" aria-expanded={open} onClick={() => onToggle(row.component.id)}
      className="min-w-[180px] flex-1 rounded-sm text-left text-[13px] font-medium hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
      {words}
    </button>
  )
}

function Movers({ row, apply }: { row: EditorRow; apply: (edit: Edit) => void }) {
  const id = row.component.id
  return (
    <>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!row.canMoveUp} onClick={() => apply((doc) => moveUp(doc, id))}>
        <ArrowUp aria-hidden className={BAR_ICON} />
        {MOVE_UP}
      </Button>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!row.canMoveDown} onClick={() => apply((doc) => moveDown(doc, id))}>
        <ArrowDown aria-hidden className={BAR_ICON} />
        {MOVE_DOWN}
      </Button>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => apply((doc) => removePart(doc, id))}>
        <Trash2 aria-hidden className={BAR_ICON} />
        {REMOVE}
      </Button>
    </>
  )
}

export function EditorList({ message, feeds, selected, apply, onToggle, onSayToAuto }: EditorListProps) {
  return (
    <ul className="m-0 flex list-none flex-col gap-2 p-0" data-testid="editor-list">
      {editorRows(message).map((row) => {
        const part = row.component
        const open = selected === part.id && opens(row)
        const key = typeof part.feed === 'string' ? part.feed : null
        return (
          <li key={part.id} data-testid={`editor-row-${part.id}`}
            className={cn('flex flex-col gap-2.5 rounded-md border border-border bg-card px-3 py-2.5', row.depth > 0 && 'ml-7', open && 'border-primary')}>
            <div className="flex flex-wrap items-center gap-2">
              <RowName row={row} open={open} onToggle={onToggle} />
              <Movers row={row} apply={apply} />
            </div>
            {open && (
              <PartFields message={message} component={part} state={key === null ? undefined : feeds[key]} apply={apply} onSayToAuto={onSayToAuto} />
            )}
          </li>
        )
      })}
    </ul>
  )
}
