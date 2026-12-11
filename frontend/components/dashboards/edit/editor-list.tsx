'use client'

/**
 * PRD-300 §5.13 (US-215, US-232) — the editor's list: every part of the dashboard in order, a row's tiles and a
 * section's parts under it, each with its name and kind ("Row 1", "a row of four"; a tile's label, "Stat"; a
 * section's title, "Section") and Move up, Move down and Remove. Move up and Move down also take a part into and out
 * of a section (lib/dashboards/section-edit.ts). A section's row folds the rows under it. Removing a section asks
 * first, naming how many tiles go with it. A part with fields (a tile, a heading, a paragraph, a section) opens from
 * its name; the open part is outlined, in the list and on the page. The page editor's rows do not drag, so these do
 * not either.
 */
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Trash2 } from 'lucide-react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { isTile } from '@/lib/dashboards/document'
import { removePart } from '@/lib/dashboards/edit'
import { HIDE_ITS_PARTS, MOVE_DOWN, MOVE_UP, REMOVE, SHOW_ITS_PARTS } from '@/lib/dashboards/labels'
import { isSection, movePartDown, movePartUp } from '@/lib/dashboards/section-edit'
import type { FeedStates, PageMessage } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { editorRows, type EditorRow } from './editor-model'
import { PartFields } from './part-fields'
import { RemoveSectionDialog } from './remove-section-dialog'
import type { Edit } from './use-dashboard-editor'

const WORDS_PARTS: ReadonlySet<string> = new Set(['Heading', 'Text'])
/** How far a row sits in, by its depth: literal, so Tailwind keeps them. */
const INDENTS: Readonly<Record<number, string>> = { 1: 'ml-7', 2: 'ml-14' }

export interface EditorListProps {
  readonly message: PageMessage
  readonly feeds: FeedStates
  readonly selected: string | null
  readonly apply: (edit: Edit) => void
  readonly onToggle: (id: string) => void
  readonly onSayToAuto: (componentId: string) => void
}

function opens(row: EditorRow): boolean {
  return isTile(row.component) || isSection(row.component) || WORDS_PARTS.has(row.component.component)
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

function Fold({ folded, onFold }: { folded: boolean; onFold: () => void }) {
  const Icon = folded ? ChevronRight : ChevronDown
  return (
    <Button type="button" size="sm" variant="ghost" className={BAR_BUTTON} aria-expanded={!folded} onClick={onFold}>
      <Icon aria-hidden className={BAR_ICON} />
      {folded ? SHOW_ITS_PARTS : HIDE_ITS_PARTS}
    </Button>
  )
}

function Movers({ row, apply, onRemove }: { row: EditorRow; apply: (edit: Edit) => void; onRemove: () => void }) {
  const id = row.component.id
  return (
    <>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!row.canMoveUp} onClick={() => apply((doc) => movePartUp(doc, id))}>
        <ArrowUp aria-hidden className={BAR_ICON} />
        {MOVE_UP}
      </Button>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!row.canMoveDown} onClick={() => apply((doc) => movePartDown(doc, id))}>
        <ArrowDown aria-hidden className={BAR_ICON} />
        {MOVE_DOWN}
      </Button>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onRemove}>
        <Trash2 aria-hidden className={BAR_ICON} />
        {REMOVE}
      </Button>
    </>
  )
}

/** The section ids folded shut, and the one whose removal is being asked about. */
function useListState() {
  const [folded, setFolded] = useState<ReadonlySet<string>>(() => new Set<string>())
  const [removing, setRemoving] = useState<string | null>(null)
  const fold = (id: string) =>
    setFolded((shut) => (shut.has(id) ? new Set([...shut].filter((one) => one !== id)) : new Set([...shut, id])))
  return { folded, fold, removing, setRemoving }
}

export function EditorList({ message, feeds, selected, apply, onToggle, onSayToAuto }: EditorListProps) {
  const { folded, fold, removing, setRemoving } = useListState()
  const shown = editorRows(message).filter((row) => row.section === null || !folded.has(row.section))
  return (
    <>
      <ul className="m-0 flex list-none flex-col gap-2 p-0" data-testid="editor-list">
        {shown.map((row) => {
          const part = row.component
          const open = selected === part.id && opens(row)
          const key = typeof part.feed === 'string' ? part.feed : null
          const section = isSection(part)
          const remove = () => (section ? setRemoving(part.id) : apply((doc) => removePart(doc, part.id)))
          return (
            <li key={part.id} data-testid={`editor-row-${part.id}`}
              className={cn('flex flex-col gap-2.5 rounded-md border border-border bg-card px-3 py-2.5', INDENTS[row.depth], open && 'border-primary')}>
              <div className="flex flex-wrap items-center gap-2">
                <RowName row={row} open={open} onToggle={onToggle} />
                {section && <Fold folded={folded.has(part.id)} onFold={() => fold(part.id)} />}
                <Movers row={row} apply={apply} onRemove={remove} />
              </div>
              {open && (
                <PartFields message={message} component={part} state={key === null ? undefined : feeds[key]} apply={apply} onSayToAuto={onSayToAuto} />
              )}
            </li>
          )
        })}
      </ul>
      <RemoveSectionDialog message={message} id={removing} onClose={() => setRemoving(null)}
        onRemove={(id) => apply((doc) => removePart(doc, id))} />
    </>
  )
}
