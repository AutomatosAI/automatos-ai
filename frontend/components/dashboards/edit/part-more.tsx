'use client'

/**
 * PRD-300 D24 (editing in place) — a part's "More": the fields that are less common than its title, its width and a
 * chart's kind (./part-fields.tsx: a table's rows shown, a list's items shown and its status colours, a figure's good
 * direction and target, how often a source refreshes and what a tile shows, a paragraph's words, what is added inside
 * a section), and Move up and Move down, the keyboard's way to move a part (into and out of a section too), offered
 * only where the move would be made. A refused edit says its sentence at the top, until the next edit.
 *
 * Beside the part it is a small popover from its "More" button; on a narrow screen, a sheet from the bottom, as the
 * editor's panel was. Which part's "More" is open is the editor's (./in-place-context.tsx), so it stays open while
 * the dashboard is drawn again after each change.
 */
import { ArrowDown, ArrowUp, MoreHorizontal } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useIsTabletOrBelow } from '@/hooks/use-mobile'
import { componentOf } from '@/lib/dashboards/document'
import { MOVE_DOWN, MOVE_UP } from '@/lib/dashboards/labels'
import { EDITING_HINT, ITS_PLACE, partMore } from '@/lib/dashboards/labels-in-place'
import { movePartDown, movePartUp } from '@/lib/dashboards/section-edit'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { moveChoices, partName } from './editor-model'
import { Field } from './field-controls'
import { FRAME_TOOL } from './frame-controls'
import { useInPlace, type InPlace } from './in-place-context'
import { PartFields } from './part-fields'
import { RefusedNote } from './refused-note'
import type { Edit } from './use-dashboard-editor'

function Moves({ id, editing, apply }: { id: string; editing: InPlace; apply: (edit: Edit) => void }) {
  const moves = moveChoices(editing.message, id)
  return (
    <Field label={ITS_PLACE}>
      <div className="flex flex-wrap gap-2">
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!moves.up}
          onClick={() => apply((doc) => movePartUp(doc, id))}>
          <ArrowUp aria-hidden className={BAR_ICON} />
          {MOVE_UP}
        </Button>
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={!moves.down}
          onClick={() => apply((doc) => movePartDown(doc, id))}>
          <ArrowDown aria-hidden className={BAR_ICON} />
          {MOVE_DOWN}
        </Button>
      </div>
    </Field>
  )
}

/** What "More" holds for the part `id`. */
export function MoreBody({ id }: { id: string }) {
  const editing = useInPlace()
  const component = editing === null ? undefined : componentOf(editing.message, id)
  if (editing === null || component === undefined) return null
  const apply = (edit: Edit) => editing.apply(edit, id)
  const key = typeof component.feed === 'string' ? component.feed : null
  return (
    <div className="flex flex-col gap-3.5" data-testid="part-more">
      <RefusedNote refused={editing.refused} at={id} testId="more-refused" />
      <PartFields message={editing.message} component={component} state={key === null ? undefined : editing.feeds[key]} apply={apply} />
      <Moves id={id} editing={editing} apply={apply} />
    </div>
  )
}

/** The part's "More" button, and beside the part, its popover. */
export function MoreButton({ id, name }: { id: string; name: string }) {
  const editing = useInPlace()
  const narrow = useIsTabletOrBelow()
  if (editing === null) return null
  const open = editing.more === id
  const button = (
    <button type="button" className={FRAME_TOOL} aria-label={partMore(name)} title={partMore(name)} aria-expanded={open}
      onClick={narrow ? () => editing.openMore(open ? null : id) : undefined}>
      <MoreHorizontal aria-hidden className="h-3.5 w-3.5" />
    </button>
  )
  if (narrow) return button
  return (
    <Popover open={open} onOpenChange={(next) => editing.openMore(next ? id : null)}>
      <PopoverTrigger asChild>{button}</PopoverTrigger>
      <PopoverContent align="end" className="max-h-[70vh] w-[340px] overflow-y-auto p-3.5" aria-label={partMore(name)}>
        <MoreBody id={id} />
      </PopoverContent>
    </Popover>
  )
}

/** On a narrow screen, the open "More" as a sheet from the bottom. */
export function MoreSheet() {
  const editing = useInPlace()
  const narrow = useIsTabletOrBelow()
  const component = editing === null || editing.more === null ? undefined : componentOf(editing.message, editing.more)
  if (!narrow || editing === null || component === undefined) return null
  const name = partName(component)
  return (
    <Sheet open onOpenChange={(open) => (open ? undefined : editing.openMore(null))}>
      <SheetContent side="bottom" className="flex max-h-[85vh] flex-col gap-3.5 overflow-y-auto" aria-label={partMore(name)}>
        <SheetTitle className="font-serif text-[21px] font-medium">{name}</SheetTitle>
        <SheetDescription className="text-[13px]">{EDITING_HINT}</SheetDescription>
        <MoreBody id={component.id} />
      </SheetContent>
    </Sheet>
  )
}
