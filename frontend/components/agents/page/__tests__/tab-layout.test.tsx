/**
 * PRD-291 §4.9a (US-401, D30) — the shared layout parts. jsdom has no layout, so these read structure, classes,
 * inline styles and document order: the columns wrap by flex-wrap from the tab's own width (no viewport
 * breakpoint class anywhere, no CSS order), document order is reading order, the side's basis follows
 * `sideWidth`, the pair and the tiles carry the auto-fit / auto-fill templates, and no file of the page holds
 * the old 720px cap.
 */
import { readdirSync, readFileSync, statSync } from 'fs'
import path from 'path'
import { useState, type ReactNode } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { READABLE_CLASS, TAB_BODY_CLASS, TabColumns, TabPair, TileGrid } from '../tab-layout'
import type { TabColumnsProps } from '../tab-layout'

const PAGE_DIR = path.resolve(__dirname, '..')
const VIEWPORT_BREAKPOINT = /^(?:sm|md|lg|xl|2xl):/
const CSS_ORDER = /(?:^|:)order-/
const OLD_CAP = 'max-w-[720px]'
/** The main column's width when it has no side. */
const MAIN_ALONE_CAP = 'max-w-[48rem]'

afterEach(cleanup)

/** A main that holds state of its own: typed text and a count. A remount would lose both. */
function Counter() {
  const [count, setCount] = useState(0)
  return (
    <>
      <label htmlFor="typed">Typed</label>
      <input id="typed" />
      <button type="button" aria-label="count" onClick={() => setCount((n) => n + 1)}>{count}</button>
    </>
  )
}

function classesOf(element: HTMLElement): readonly string[] {
  return element.className.split(/\s+/).filter(Boolean)
}

/** True when `first` comes before `second` in the document. */
function precedes(first: HTMLElement, second: HTMLElement): boolean {
  return Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)
}

function renderColumns(props: Partial<TabColumnsProps> = {}) {
  return render(<TabColumns main={<p>Fields</p>} side={<p>Facts</p>} {...props} />)
}

describe('TabColumns', () => {
  it('draws the main and the side areas in a wrapping container', () => {
    renderColumns()
    const container = screen.getByTestId('tab-columns')
    expect(screen.getByTestId('tab-main')).toHaveTextContent('Fields')
    expect(screen.getByTestId('tab-side')).toHaveTextContent('Facts')
    expect(container).toHaveClass('flex', 'flex-wrap', 'items-start')
  })

  it("puts the main first with sideAt='end' (the default)", () => {
    renderColumns()
    expect(precedes(screen.getByTestId('tab-main'), screen.getByTestId('tab-side'))).toBe(true)
  })

  it("puts the side first with sideAt='start'", () => {
    renderColumns({ sideAt: 'start' })
    expect(precedes(screen.getByTestId('tab-side'), screen.getByTestId('tab-main'))).toBe(true)
  })

  it('stacks by wrapping: the main has a large grow, a zero basis and a share of the width; the side a fixed basis', () => {
    renderColumns()
    expect(screen.getByTestId('tab-main')).toHaveClass('grow-[9999]', 'basis-0', 'min-w-[55%]')
    expect(screen.getByTestId('tab-side')).toHaveClass('grow', 'min-w-0', 'basis-[22rem]')
  })

  it('sideWidth changes the side basis', () => {
    renderColumns({ sideWidth: 'wide' })
    const side = screen.getByTestId('tab-side')
    expect(side).toHaveClass('basis-[28rem]')
    expect(side).not.toHaveClass('basis-[22rem]')
  })

  it('with a side, the main carries no alone cap', () => {
    renderColumns()
    expect(screen.getByTestId('tab-main')).not.toHaveClass(MAIN_ALONE_CAP)
  })

  it.each([null, undefined])('with side=%s: the same container, a main held to a card width, and no side area', (side) => {
    renderColumns({ side, testId: 'columns-alone' })
    const container = screen.getByTestId('columns-alone')
    const main = screen.getByTestId('tab-main')
    expect(container).toHaveClass('flex', 'flex-wrap', 'items-start')
    expect(container).toContainElement(main)
    expect(main).toHaveTextContent('Fields')
    expect(main).toHaveClass(MAIN_ALONE_CAP)
    expect(main).not.toHaveClass('min-w-[55%]')
    expect(screen.queryByTestId('tab-side')).toBeNull()
    expect(classesOf(main).filter((c) => VIEWPORT_BREAKPOINT.test(c) || CSS_ORDER.test(c))).toEqual([])
  })

  it.each(['end', 'start'] as const)(
    'keeps the main mounted (its state) when the side comes and goes, sideAt=%s',
    (sideAt) => {
      const columns = (side: ReactNode | null) => <TabColumns main={<Counter />} side={side} sideAt={sideAt} />
      const { rerender } = render(columns(null))
      const input = screen.getByLabelText('Typed') as HTMLInputElement
      fireEvent.change(input, { target: { value: 'kept' } })
      fireEvent.click(screen.getByRole('button', { name: 'count' }))
      rerender(columns(<p>Facts</p>))
      expect(screen.getByTestId('tab-side')).toHaveTextContent('Facts')
      expect(screen.getByLabelText('Typed')).toBe(input)
      expect(input.value).toBe('kept')
      expect(screen.getByRole('button', { name: 'count' })).toHaveTextContent('1')
      rerender(columns(null))
      expect(screen.queryByTestId('tab-side')).toBeNull()
      expect(screen.getByLabelText('Typed')).toBe(input)
      expect(screen.getByRole('button', { name: 'count' })).toHaveTextContent('1')
    },
  )

  it('uses no viewport breakpoint class and no CSS order, on either side', () => {
    for (const sideAt of ['end', 'start'] as const) {
      const { unmount } = renderColumns({ sideAt, testId: `columns-${sideAt}` })
      const parts = [screen.getByTestId(`columns-${sideAt}`), screen.getByTestId('tab-main'), screen.getByTestId('tab-side')]
      for (const part of parts) {
        expect(classesOf(part).filter((c) => VIEWPORT_BREAKPOINT.test(c) || CSS_ORDER.test(c))).toEqual([])
        expect(part.style.order).toBe('')
      }
      unmount()
    }
  })
})

describe('TabPair', () => {
  it('lays its areas on an auto-fit grid of 26rem minimum', () => {
    render(<TabPair><section>Recent</section><section>Reports</section></TabPair>)
    const pair = screen.getByTestId('tab-pair')
    expect(pair).toHaveClass('grid')
    expect(pair.style.gridTemplateColumns).toBe('repeat(auto-fit, minmax(min(100%, 26rem), 1fr))')
    expect(classesOf(pair).filter((c) => VIEWPORT_BREAKPOINT.test(c))).toEqual([])
  })

  it('pairs two fields of a form at a smaller minimum, so they stay side by side in a main column', () => {
    render(<TabPair of="field"><label>Name</label><label>Job title</label></TabPair>)
    const pair = screen.getByTestId('tab-pair')
    expect(pair.style.gridTemplateColumns).toBe('repeat(auto-fit, minmax(min(100%, 15rem), 1fr))')
    expect(pair).toHaveClass('gap-5')
  })
})

describe('TileGrid', () => {
  it.each([
    ['xsmall', '10rem'],
    ['small', '15rem'],
    ['medium', '20rem'],
    ['large', '24rem'],
  ] as const)('a %s tile is an auto-fill grid of %s minimum', (tile, min) => {
    render(<TileGrid tile={tile}><div>Tile</div></TileGrid>)
    expect(screen.getByTestId('tile-grid').style.gridTemplateColumns).toBe(`repeat(auto-fill, minmax(min(100%, ${min}), 1fr))`)
  })

  it('is medium and a div by default', () => {
    render(<TileGrid><div>Tile</div></TileGrid>)
    const grid = screen.getByTestId('tile-grid')
    expect(grid.tagName).toBe('DIV')
    expect(grid.style.gridTemplateColumns).toBe('repeat(auto-fill, minmax(min(100%, 20rem), 1fr))')
  })

  it("renders a list with as='ul', and takes a caller's classes and test id", () => {
    render(<TileGrid as="ul" className="mt-2" testId="persona-tiles"><li>One</li></TileGrid>)
    const grid = screen.getByTestId('persona-tiles')
    expect(grid.tagName).toBe('UL')
    expect(grid).toHaveClass('grid', 'mt-2')
    expect(screen.getByRole('listitem')).toHaveTextContent('One')
  })
})

describe('the classes', () => {
  it('the tab body keeps the page padding and a generous cap, not the old one', () => {
    expect(TAB_BODY_CLASS).toContain('max-w-[1600px]')
    expect(TAB_BODY_CLASS).toContain('px-4')
    expect(TAB_BODY_CLASS).not.toContain(OLD_CAP)
  })

  it('the readable measure is 65 characters', () => {
    expect(READABLE_CLASS).toBe('max-w-prose')
  })
})

/** Every .ts and .tsx file under the page's folder, tests left out. */
function pageSources(dir: string): readonly string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name)
    if (statSync(full).isDirectory()) return name === '__tests__' ? [] : pageSources(full)
    return /\.tsx?$/.test(name) ? [full] : []
  })
}

describe('no tab is held to the old one-column width', () => {
  it(`no source file of the page contains ${OLD_CAP}`, () => {
    const capped = pageSources(PAGE_DIR)
      .filter((file) => readFileSync(file, 'utf8').includes(OLD_CAP))
      .map((file) => path.relative(PAGE_DIR, file))
    expect(capped).toEqual([])
  })
})
