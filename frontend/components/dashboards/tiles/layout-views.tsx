'use client'

/**
 * PRD-300 §5.2 (US-210) — the four parts of a dashboard that are not tiles: `Stack` (its children top to bottom, gap
 * 16; the page itself is one), `Columns` (its children side by side at equal widths and heights, gap 16, falling by
 * the dashboard's own measured width: ./columns-rule.ts), `Heading` (the heading role, 20/26) and `Text` (the text
 * role, 14/22, at most 72 characters a line). No frame, no source line, no menu. A heading's or a paragraph's words
 * are plain text: a text node, never HTML or markdown, whatever a page or a connected app holds.
 *
 * PRD-300 US-232: `Section` is a `section` element named by its title, the title drawn as the dashboard's heading is,
 * a rule above it, and its children under it as a `Stack` draws them, so a heading and its tiles stay one group (a
 * narrow screen never splits the title from its first row). It does not fold on the open dashboard.
 *
 * PRD-300 D23 (editing in place): on a dashboard, `Stack` (the root, and the one inside a `Section`) draws its
 * children on a grid of 12 columns, gap 16, each child spanning its `width` (./grid-slot.tsx says how the span reaches
 * the element the grid lays out); a `Columns` keeps its equal columns and tells its children they are off the grid, so
 * their widths are ignored there.
 *
 * PRD-300 D24 (editing in place): while the dashboard is edited (./part-editing.tsx), a heading's words and a section's
 * title are drawn by the editor, as a title changed by clicking it, in the same look.
 *
 * PRD-300 US-221: on a module's page (the surface's `look`, ./surface-context.tsx) the same four views keep the look a
 * module's page always had: `Stack` gap 24, `Columns` one under another and side by side from the window's `md`
 * width (not the measured one), the page's own heading and paragraph styles. Space between parts is a flex or grid
 * gap, never a margin on the children: each child is the renderer's own element, drawn with `display: contents`, which
 * has no box for a margin to move.
 */
import { Fragment, useId, type ReactNode } from 'react'

import { columnsFor } from './columns-rule'
import { OnGrid } from './grid-slot'
import { usePartEditing } from './part-editing'
import { useSurfaceFacts } from './surface-context'

type BuildChild = (id: string) => ReactNode

/** Grid classes by the number of columns drawn: literal, so Tailwind keeps them. */
const GRID_COLUMNS: Readonly<Record<number, string>> = {
  1: 'grid-cols-1',
  2: 'grid-cols-2',
  3: 'grid-cols-3',
  4: 'grid-cols-4',
}

/** A module page's `Columns`, by the number of children: literal, so Tailwind keeps them. */
const MODULE_COLUMNS: Readonly<Record<number, string>> = {
  2: 'md:grid-cols-2',
  3: 'md:grid-cols-3',
  4: 'md:grid-cols-4',
}

/** The ids among a container's children; anything else the binder hands over is left out. */
export function childIds(children: readonly unknown[]): readonly string[] {
  return children.filter((child): child is string => typeof child === 'string')
}

function Children({ ids, buildChild }: { ids: readonly string[]; buildChild: BuildChild }) {
  return (
    <>
      {ids.map((id) => (
        <Fragment key={id}>{buildChild(id)}</Fragment>
      ))}
    </>
  )
}

export function StackView({ ids, buildChild }: { ids: readonly string[]; buildChild: BuildChild }) {
  const { look } = useSurfaceFacts()
  if (look === 'module') {
    return (
      <div className="flex flex-col gap-6">
        <Children ids={ids} buildChild={buildChild} />
      </div>
    )
  }
  return (
    <div data-grid="parts" className="grid grid-cols-12 gap-4">
      <OnGrid on>
        <Children ids={ids} buildChild={buildChild} />
      </OnGrid>
    </div>
  )
}

function ModuleColumnsView({ ids, buildChild }: { ids: readonly string[]; buildChild: BuildChild }) {
  return (
    <div className={`grid grid-cols-1 gap-6 ${MODULE_COLUMNS[ids.length] ?? ''}`}>
      <Children ids={ids} buildChild={buildChild} />
    </div>
  )
}

export function ColumnsView({ ids, buildChild }: { ids: readonly string[]; buildChild: BuildChild }) {
  const { look, width } = useSurfaceFacts()
  if (look === 'module') return <ModuleColumnsView ids={ids} buildChild={buildChild} />
  const drawn = columnsFor(ids.length, width)
  return (
    <div data-columns={drawn} className={`grid items-stretch gap-4 ${GRID_COLUMNS[drawn] ?? GRID_COLUMNS[1]}`}>
      <OnGrid on={false}>
        <Children ids={ids} buildChild={buildChild} />
      </OnGrid>
    </div>
  )
}

/** The words of a heading or a paragraph: a bound value the data model does not hold yet draws nothing. */
function wordsOf(text: unknown): string {
  return typeof text === 'string' ? text : ''
}

/** A heading's look: a module page's own, and the dashboard's heading role. */
const MODULE_HEADING = 'text-lg font-semibold text-foreground'
const DASHBOARD_HEADING = 'pt-1.5 font-serif text-[20px] font-medium leading-[26px] tracking-[-0.01em]'

export function HeadingView({ id, text }: { id: string; text: unknown }) {
  const { look } = useSurfaceFacts()
  const editing = usePartEditing()
  const words = wordsOf(text)
  if (look === 'module') return <h2 className={MODULE_HEADING}>{words}</h2>
  if (words === '') return null
  if (editing !== null) return <>{editing.title({ id, words, className: DASHBOARD_HEADING, level: 2 })}</>
  return <h2 className={DASHBOARD_HEADING}>{words}</h2>
}

interface SectionViewProps {
  readonly id: string
  readonly title: unknown
  readonly ids: readonly string[]
  readonly buildChild: BuildChild
}

export function SectionView({ id, title, ids, buildChild }: SectionViewProps) {
  const { look } = useSurfaceFacts()
  const editing = usePartEditing()
  const titleId = useId()
  const className = look === 'module' ? MODULE_HEADING : DASHBOARD_HEADING
  const words = wordsOf(title)
  return (
    <section aria-labelledby={titleId} className="flex flex-col gap-2.5 border-t border-border pt-2.5">
      {editing === null ? (
        <h2 id={titleId} className={className}>
          {words}
        </h2>
      ) : (
        editing.title({ id, words, className, level: 2, headingId: titleId })
      )}
      <StackView ids={ids} buildChild={buildChild} />
    </section>
  )
}

export function TextView({ text }: { text: unknown }) {
  const { look } = useSurfaceFacts()
  const words = wordsOf(text)
  if (look === 'module') return <p className="whitespace-pre-line text-sm text-muted-foreground">{words}</p>
  if (words === '') return null
  return <p className="max-w-[72ch] whitespace-pre-line text-sm leading-[1.55] text-foreground">{words}</p>
}

/**
 * Marks a part of a module's page with its id (`dp-<id>`), as a module's page always did; a dashboard's parts carry
 * nothing extra.
 */
export function PartMark({ id, children }: { id: string; children: ReactNode }) {
  const { look } = useSurfaceFacts()
  if (look !== 'module') return <>{children}</>
  return <div data-testid={`dp-${id}`}>{children}</div>
}
