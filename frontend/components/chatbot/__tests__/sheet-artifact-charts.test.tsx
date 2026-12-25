/** The charts under a sheet are the ones under a text answer: headed Charts, each with Download and Copy. */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SheetArtifact } from '../sheet-artifact'
import { TextArtifact } from '../text-artifact'

const toastSuccess = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { success: toastSuccess, error: vi.fn() } }))

const METADATA = {
  columns: ['month'],
  data: [{ month: 'June' }],
  pandas_ai: { summary: 'Sales', charts: [{ filename: 'sales.png', mime_type: 'image/png', base64: 'QUJD' }] },
}
const CHART_DATA = 'data:image/png;base64,QUJD'

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(navigator, 'clipboard')
})

describe('the charts of an artifact', () => {
  it.each([
    ['a sheet', () => <SheetArtifact metadata={METADATA} />],
    ['a text answer', () => <TextArtifact content="" metadata={METADATA} />],
  ])('%s shows each one under the heading Charts', (_what, artifact) => {
    render(artifact())
    expect(screen.getByRole('heading', { name: 'Charts' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'sales.png' })).toHaveAttribute('src', CHART_DATA)
    expect(screen.getByRole('button', { name: 'Download' })).toBeInTheDocument()
  })

  it('a sheet copies a chart', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    render(<SheetArtifact metadata={METADATA} />)
    fireEvent.click(screen.getByRole('button', { name: 'Copy' }))
    await waitFor(() => expect(toastSuccess).toHaveBeenCalledWith('Copied to clipboard'))
    expect(writeText).toHaveBeenCalledWith(CHART_DATA)
  })

  it('a sheet with none has no Charts heading', () => {
    render(<SheetArtifact metadata={{ ...METADATA, pandas_ai: null }} />)
    expect(screen.queryByRole('heading', { name: 'Charts' })).toBeNull()
  })
})
