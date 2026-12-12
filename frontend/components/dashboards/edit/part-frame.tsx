'use client'

/**
 * PRD-300 D24 (editing in place) — the frame each part of a dashboard is drawn in while it is edited, in the look of
 * the Command Center's Customize: a dashed edge, and the controls placed over its top edge, not laid out with the
 * part (the part sits under them, the frame keeping room for as many lines as they take at its width):
 * - on the left, the drag handle, Ask Auto, More (./part-more.tsx) and Remove (a section after asking);
 * - on the right, its width (Quarter, Third, Half, 2/3, Full), on a chart its kind, and on a chart of bars with one
 *   series its colours (One colour, Colour each bar); they wrap under each other where the part is narrow. A part of a row the editor kept has no width: the row gives each the same.
 *
 * Dragging is the browser's own (HTML5), as the Command Center's: the handle drags the frame; over another part, a
 * line shows where it would land (before or after it), and over a section's body the section is marked, to drop it
 * in. A drop is Data's `moveTo` (./in-place-model.ts `dropMove`); a refused one says its sentence on the part for a
 * few seconds. Below the narrowest step of the dashboard's width (every part the whole width) there is no handle:
 * "More" moves a part there.
 */
import { useRef, type DragEvent, type ReactNode, type RefObject } from 'react'

import { ALL_FALL_TO_ONE } from '@/components/dashboards/tiles/columns-rule'
import { useSurfaceFacts } from '@/components/dashboards/tiles/surface-context'
import { useElementWidth } from '@/components/dashboards/tiles/use-element-width'
import { CHART_KINDS, PART_WIDTHS, type ChartKind } from '@/lib/a2ui/limits'
import { componentOf, parentOf } from '@/lib/dashboards/document'
import { setChartKind, setColourEachBar } from '@/lib/dashboards/edit'
import { CHART_KIND_WORDS } from '@/lib/dashboards/labels'
import { BAR_COLOUR_WORDS, WIDTH_WORDS, partBarColours, partKinds, partWidths } from '@/lib/dashboards/labels-in-place'
import { isSection } from '@/lib/dashboards/section-edit'
import type { PageComponent } from '@/lib/dashboards/types'
import { setWidth, widthOf } from '@/lib/dashboards/width-edit'
import { cn } from '@/lib/utils'

import { partName } from './editor-model'
import { AskAutoButton, Chips, DragHandle, RemoveButton } from './frame-controls'
import { useInPlace, type InPlace } from './in-place-context'
import { BAR_COLOURINGS, bandLines, barColouringOf, chipGroups, dropPlace, takesBarColours } from './in-place-model'
import { MoreButton } from './part-more'
import { RefusedNote } from './refused-note'

const STACK = 'Stack'
const COLUMNS = 'Columns'
const CHART = 'Chart'
/** Room above the part for its controls, by how many lines they take: literal, so Tailwind keeps them. */
const BAND_ROOM: Readonly<Record<number, string>> = { 1: 'pt-10', 2: 'pt-[68px]', 3: 'pt-24' }
/** Where the line of a drop is drawn: in the gap beside or above or under the part. */
const DROP_LINES = {
  x: { before: 'inset-y-1 -left-2 w-0.5', after: 'inset-y-1 -right-2 w-0.5' },
  y: { before: 'inset-x-1 -top-2 h-0.5', after: 'inset-x-1 -bottom-2 h-0.5' },
} as const

function chartKindOf(component: PageComponent): ChartKind {
  return CHART_KINDS.find((kind) => kind === component.kind) ?? 'bar'
}

/** The frame's answers to a drag over it. */
function dropHandlers(editing: InPlace, id: string, section: boolean) {
  const placeOf = (event: DragEvent<HTMLElement>) =>
    dropPlace(event.currentTarget.getBoundingClientRect(), { x: event.clientX, y: event.clientY }, section)
  return {
    onDragOver: (event: DragEvent<HTMLElement>) => {
      if (editing.dragging === null) return
      event.preventDefault()
      event.stopPropagation()
      editing.markDrop(editing.dragging === id ? null : { id, ...placeOf(event) })
    },
    onDragLeave: (event: DragEvent<HTMLElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) editing.unmark(id)
    },
    onDrop: (event: DragEvent<HTMLElement>) => {
      if (editing.dragging === null) return
      event.preventDefault()
      event.stopPropagation()
      editing.drop({ id, place: placeOf(event).place })
    },
  }
}

interface BandProps {
  readonly component: PageComponent
  readonly name: string
  readonly inRow: boolean
  readonly dragOn: boolean
  readonly editing: InPlace
  readonly frame: RefObject<HTMLElement>
}

function Band({ component, name, inRow, dragOn, editing, frame }: BandProps) {
  const id = component.id
  return (
    <div className="absolute inset-x-1.5 top-1.5 z-10 flex items-start justify-between gap-2">
      <div className="flex flex-none items-center gap-1">
        {dragOn && <DragHandle name={name} frame={frame} onStart={() => editing.startDrag(id)} onEnd={editing.endDrag} />}
        <AskAutoButton name={name} onAsk={() => editing.onAskAuto(id)} />
        <MoreButton id={id} name={name} />
        <RemoveButton name={name} onRemove={() => editing.remove(id)} />
      </div>
      <div className="flex min-w-0 flex-1 flex-wrap items-start justify-end gap-1">
        {!inRow && (
          <Chips label={partWidths(name)} choices={PART_WIDTHS} words={WIDTH_WORDS} value={widthOf(component)}
            onPick={(width) => editing.apply((doc) => setWidth(doc, id, width), id)} />
        )}
        {component.component === CHART && (
          <Chips label={partKinds(name)} choices={CHART_KINDS} words={CHART_KIND_WORDS} value={chartKindOf(component)}
            onPick={(kind) => editing.apply((doc) => setChartKind(doc, id, kind), id)} />
        )}
        {takesBarColours(component) && (
          <Chips label={partBarColours(name)} choices={BAR_COLOURINGS} words={BAR_COLOUR_WORDS} value={barColouringOf(component)}
            onPick={(colouring) => editing.apply((doc) => setColourEachBar(doc, id, colouring === 'each'), id)} />
        )}
      </div>
    </div>
  )
}

export function PartFrame({ id, children }: { id: string; children: ReactNode }) {
  const editing = useInPlace()
  const frame = useRef<HTMLDivElement>(null)
  const measured = useElementWidth(frame)
  const { width: dashboardWidth } = useSurfaceFacts()
  const component = editing === null ? undefined : componentOf(editing.message, id)
  if (editing === null || component === undefined || component.component === STACK) return <>{children}</>
  const inRow = parentOf(editing.message, id)?.component === COLUMNS
  const name = partName(component)
  const lines = bandLines(chipGroups(component, inRow), measured)
  const mark = editing.mark?.id === id ? editing.mark : null
  return (
    <div ref={frame} data-testid={`frame-${id}`} data-part-frame={id} data-drop={mark?.place}
      className={cn(
        'relative grid min-w-0 grid-cols-1 rounded-xl border border-dashed border-primary/30 p-1.5',
        BAND_ROOM[lines] ?? BAND_ROOM[1],
        editing.dragging === id && 'opacity-50',
        mark?.place === 'into' && 'border-solid border-primary bg-primary/5',
      )}
      {...dropHandlers(editing, id, isSection(component))}>
      <Band component={component} name={name} inRow={inRow} editing={editing} frame={frame}
        dragOn={dashboardWidth === null || dashboardWidth >= ALL_FALL_TO_ONE} />
      {children}
      {mark !== null && mark.place !== 'into' && (
        <span aria-hidden data-testid="drop-line" data-place={mark.place}
          className={cn('pointer-events-none absolute rounded-full bg-primary', DROP_LINES[mark.axis][mark.place])} />
      )}
      <RefusedNote brief refused={editing.refused} at={id} testId="part-refused" className="absolute inset-x-1.5 top-full z-20 mt-1" />
    </div>
  )
}
