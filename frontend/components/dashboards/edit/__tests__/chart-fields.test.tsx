/**
 * PRD-300, more chart kinds — a tile's new options in its "More": a figure against its target is drawn as a bar or a
 * ring; a figure's trend line is shown or hidden where its source gives a trend, and where it gives none a line says
 * Auto adds one. Each pick is Data's edit, handed to the editor; any other tile has neither option.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import { CHART_DOCUMENT } from '@/lib/dashboards/__tests__/chart-fixtures'
import { componentOf } from '@/lib/dashboards/document'
import type { Edited } from '@/lib/dashboards/edit'
import { RING_FIELD, RING_WORDS, TREND_ASK_AUTO, TREND_FIELD, TREND_WORDS } from '@/lib/dashboards/labels-charts'
import type { PageMessage } from '@/lib/dashboards/types'

import { ChartFields } from '../chart-fields'

type Edit = (message: PageMessage) => Edited

function drawn(id: string, message: PageMessage = CHART_DOCUMENT) {
  const apply = vi.fn<(edit: Edit) => void>()
  render(<ChartFields message={message} component={componentOf(message, id)!} apply={apply} />)
  return apply
}

/** What the one edit handed to the editor makes of the page. */
function editedBy(apply: ReturnType<typeof drawn>, message: PageMessage = CHART_DOCUMENT): Edited {
  expect(apply).toHaveBeenCalledTimes(1)
  return apply.mock.calls[0][0](message)
}

afterEach(cleanup)

describe("a target's ring", () => {
  it('is a bar until picked, and picking the ring writes it on', () => {
    const apply = drawn('goal')
    expect(screen.getByText(RING_FIELD)).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: RING_WORDS.bar })).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(screen.getByRole('radio', { name: RING_WORDS.ring }))
    expect(componentOf(editedBy(apply).message, 'goal')?.ring).toBe(true)
  })
})

describe("a figure's trend line", () => {
  it('is hidden until picked where its source gives a trend, and showing it binds it to that source', () => {
    const apply = drawn('joined')
    expect(screen.getByRole('radio', { name: TREND_WORDS.hidden })).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(screen.getByRole('radio', { name: TREND_WORDS.shown }))
    expect(componentOf(editedBy(apply).message, 'joined')?.trend).toEqual({ '@path': '/feeds/signups/data/trend' })
  })

  it('says Auto adds one where the source gives none, with nothing to pick', () => {
    drawn('flat')
    expect(screen.getByText(TREND_FIELD)).toBeInTheDocument()
    expect(screen.getByTestId('trend-ask-auto')).toHaveTextContent(TREND_ASK_AUTO)
    expect(screen.queryByRole('radio')).toBeNull()
  })
})

describe('any other tile', () => {
  it('has neither option', () => {
    drawn('one')
    expect(screen.queryByText(RING_FIELD)).toBeNull()
    expect(screen.queryByText(TREND_FIELD)).toBeNull()
  })
})
