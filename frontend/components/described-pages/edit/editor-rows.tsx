'use client'

/**
 * PRD-288 Wave 3 (§11.7) — one part of the page in the editor: its name in plain words, the
 * controls of its kind, and move up, move down and remove.
 */
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { setText } from '@/lib/described-pages/edit/document-edits'
import { moveChild, type OutlineRow } from '@/lib/described-pages/edit/document-tree'
import {
  COMPONENT_NAMES,
  MOVE_DOWN,
  MOVE_UP,
  RECORDS_UNAVAILABLE,
  REMOVE,
  TEXT_LABEL,
  partTitle,
} from '@/lib/described-pages/edit/labels'
import { MAX_HEADING_LENGTH, MAX_TEXT_LENGTH } from '@/lib/described-pages/edit/caps'
import type { RecordTypeView } from '@/lib/described-pages/types'

import type { ApplyEdit } from './edit-types'
import { RecordListControls } from './record-list-controls'
import { TilesControls } from './tiles-controls'

interface RowProps {
  readonly row: OutlineRow
  readonly types: readonly RecordTypeView[]
  readonly apply: ApplyEdit
  readonly onRemove: (id: string) => void
}

function KindControls({ row, types, apply }: Omit<RowProps, 'onRemove'>) {
  const part = row.component
  if (part.component === 'RecordList') {
    const type = types.find((candidate) => candidate.name === part.type)
    return type ? <RecordListControls list={part} type={type} apply={apply} /> : <p className="text-xs text-muted-foreground">{RECORDS_UNAVAILABLE}</p>
  }
  if (part.component === 'Tiles') return <TilesControls tiles={part} types={types} apply={apply} />
  if (part.component === 'Heading') {
    return <Input aria-label={TEXT_LABEL} value={part.text} maxLength={MAX_HEADING_LENGTH}
      onChange={(event) => apply((doc) => setText(doc, part.id, event.target.value))} />
  }
  if (part.component === 'Text') {
    return <Textarea aria-label={TEXT_LABEL} value={part.text} maxLength={MAX_TEXT_LENGTH}
      onChange={(event) => apply((doc) => setText(doc, part.id, event.target.value))} />
  }
  return null
}

function Movers({ row, apply, onRemove }: Pick<RowProps, 'row' | 'apply' | 'onRemove'>) {
  const id = row.component.id
  if (!row.canRemove) return null
  return (
    <div className="flex gap-1">
      <Button size="sm" variant="ghost" disabled={!row.canMoveUp} onClick={() => apply((doc) => moveChild(doc, id, 'up'))}>
        {MOVE_UP}
      </Button>
      <Button size="sm" variant="ghost" disabled={!row.canMoveDown} onClick={() => apply((doc) => moveChild(doc, id, 'down'))}>
        {MOVE_DOWN}
      </Button>
      <Button size="sm" variant="ghost" onClick={() => onRemove(id)}>
        {REMOVE}
      </Button>
    </div>
  )
}

export function EditorRow(props: RowProps) {
  const { row } = props
  const part = row.component
  return (
    <li className="space-y-2 rounded-md border border-border bg-card p-3" data-testid={`editor-row-${part.id}`}
      style={{ marginLeft: `${row.depth * 12}px` }}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm font-medium text-foreground">{partTitle(COMPONENT_NAMES[part.component], part.id)}</p>
        <Movers row={row} apply={props.apply} onRemove={props.onRemove} />
      </div>
      <KindControls row={row} types={props.types} apply={props.apply} />
    </li>
  )
}
