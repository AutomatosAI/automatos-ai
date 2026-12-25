/**
 * The artifact viewer's full screen button covers the window and gives it back. The artifact itself is not drawn
 * again when the chat beside it is, although the chat hands the viewer a new onClose each time.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Artifact } from '@/types'

const drawn = vi.hoisted(() => ({ text: 0 }))
vi.mock('../text-artifact', () => ({
  TextArtifact: ({ content }: { content: string }) => {
    drawn.text += 1
    return <p>{content}</p>
  },
}))
vi.mock('../code-artifact', () => ({ CodeArtifact: () => null }))
vi.mock('../sheet-artifact', () => ({ SheetArtifact: () => null }))
vi.mock('../document-artifact', () => ({ DocumentArtifact: () => null }))

import { ArtifactViewer } from '../artifact-viewer'

const REPORT: Artifact = { id: 'a1', kind: 'text', title: 'Report', content: 'The whole report' }

beforeEach(() => {
  drawn.text = 0
})
afterEach(cleanup)

describe('ArtifactViewer', () => {
  it('covers the window on Enter fullscreen, and goes back on Exit fullscreen', () => {
    const { container } = render(<ArtifactViewer artifact={REPORT} onClose={vi.fn()} />)
    const viewer = container.firstElementChild
    expect(viewer).not.toHaveClass('fixed')

    fireEvent.click(screen.getByRole('button', { name: 'Enter fullscreen' }))
    expect(viewer).toHaveClass('fixed', 'inset-0')

    fireEvent.click(screen.getByRole('button', { name: 'Exit fullscreen' }))
    expect(viewer).not.toHaveClass('fixed')
  })

  it('draws the artifact once while the chat beside it draws again', () => {
    const { rerender } = render(<ArtifactViewer artifact={REPORT} onClose={() => undefined} />)
    rerender(<ArtifactViewer artifact={REPORT} onClose={() => undefined} />)
    expect(drawn.text).toBe(1)

    rerender(<ArtifactViewer artifact={{ ...REPORT, content: 'Another report' }} onClose={() => undefined} />)
    expect(screen.getByText('Another report')).toBeInTheDocument()
  })
})
