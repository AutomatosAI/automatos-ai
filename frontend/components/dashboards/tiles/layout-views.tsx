'use client'

/**
 * PRD-300 §5.2 (US-210) — the four parts of a dashboard that are not tiles: `Stack` (its children top to bottom, gap
 * 16; the page itself is one), `Columns` (its children side by side at equal widths and heights, gap 16, falling by
 * the dashboard's own measured width: ./columns-rule.ts), `Heading` (the heading role, 20/26) and `Text` (the text
 * role, 14/22, at most 72 characters a line). No frame, no source line, no menu. A heading's or a paragraph's words
 * are plain text: a text node, never HTML or markdown, whatever a page or a connected app holds.
 */
import { Fragment, type ReactNode } from 'react'

import { columnsFor } from './columns-rule'
import { useSurfaceFacts } from './surface-context'

type BuildChild = (id: string) => ReactNode

/** Grid classes by the number of columns drawn: literal, so Tailwind keeps them. */
const GRID_COLUMNS: Readonly<Record<number, string>> = {
  1: 'grid-cols-1',
  2: 'grid-cols-2',
  3: 'grid-cols-3',
  4: 'grid-cols-4',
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
  return (
    <div className="flex flex-col gap-4">
      <Children ids={ids} buildChild={buildChild} />
    </div>
  )
}

export function ColumnsView({ ids, buildChild }: { ids: readonly string[]; buildChild: BuildChild }) {
  const { width } = useSurfaceFacts()
  const drawn = columnsFor(ids.length, width)
  return (
    <div data-columns={drawn} className={`grid items-stretch gap-4 ${GRID_COLUMNS[drawn] ?? GRID_COLUMNS[1]}`}>
      <Children ids={ids} buildChild={buildChild} />
    </div>
  )
}

/** The words of a heading or a paragraph: a bound value the data model does not hold yet draws nothing. */
function wordsOf(text: unknown): string {
  return typeof text === 'string' ? text : ''
}

export function HeadingView({ text }: { text: unknown }) {
  const words = wordsOf(text)
  if (words === '') return null
  return <h2 className="pt-1.5 font-serif text-[20px] font-medium leading-[26px] tracking-[-0.01em]">{words}</h2>
}

export function TextView({ text }: { text: unknown }) {
  const words = wordsOf(text)
  if (words === '') return null
  return <p className="max-w-[72ch] whitespace-pre-line text-sm leading-[1.55] text-foreground">{words}</p>
}
