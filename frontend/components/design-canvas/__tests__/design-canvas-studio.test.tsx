import React from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const mockApi = vi.hoisted(() => ({
  getDesignCanvasBrandMd: vi.fn(),
  designCanvasChat: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: mockApi }))

// Mock the vendored runtime bundle to keep JSDOM tests fast and deterministic
vi.mock('@/lib/design-canvas/vendor/runtime.bundle', () => ({
  buildPreviewDocument: (source: string) => `<!doctype html><html><body><pre>${source}</pre></body></html>`,
  isIframeErrorMessage: (data: unknown) =>
    Boolean(data && typeof data === 'object' && (data as { type?: string }).type === 'IFRAME_ERROR'),
}))

import { DesignCanvasStudio } from '../design-canvas-studio'

describe('DesignCanvasStudio (IDEA-040 spike)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockApi.getDesignCanvasBrandMd.mockResolvedValue({
      brand_md: '---\nversion: "1.0"\nname: Test\n---',
      workspace_name: 'Test',
      has_brand_kit: true,
    })
  })

  it('renders a strictly sandboxed preview iframe and loads workspace Brand Kit badge', async () => {
    render(<DesignCanvasStudio />)
    const iframe = screen.getByTitle('Automatos Design Canvas Preview') as HTMLIFrameElement
    expect(iframe.getAttribute('sandbox')).toBe('allow-scripts')
    expect(iframe.getAttribute('srcdoc')).toContain('Cluster War Room')

    await waitFor(() => {
      expect(screen.getByText('Brand Kit linked')).toBeTruthy()
    })
  })

  it('captures ELEMENT_SELECTED pin comments and sends them to Auto canvas chat to update the preview', async () => {
    mockApi.designCanvasChat.mockResolvedValue({
      reply: 'Updated the pinned heading copy.',
      code: 'function App() { return <h1>Brand New Heading From Chat</h1>; }',
      file_path: 'App.jsx',
      changed: true,
      used_llm: true,
      model: 'claude-sonnet-4-6',
    })

    render(<DesignCanvasStudio />)

    // Simulate iframe postMessage from overlay.ts when user clicks an element in Pin Comment mode
    fireEvent(
      window,
      new MessageEvent('message', {
        data: {
          __codesign: true,
          type: 'ELEMENT_SELECTED',
          selector: '#canvas-title',
          path: ['div#root', 'header', 'h1#canvas-title'],
          text: 'Cluster War Room — Live Triage',
        },
      }),
    )

    await waitFor(() => {
      expect(screen.getByText(/h1#canvas-title/)).toBeTruthy()
    })

    const textarea = screen.getByLabelText('Tell Auto how to change the canvas')
    fireEvent.change(textarea, { target: { value: 'Rewrite this heading' } })
    fireEvent.click(screen.getByLabelText('Send canvas prompt'))

    await waitFor(() => {
      expect(mockApi.designCanvasChat).toHaveBeenCalledWith(
        expect.objectContaining({
          message: 'Rewrite this heading',
          pinned_anchor: expect.objectContaining({ selector: '#canvas-title' }),
        }),
      )
    })

    await waitFor(() => {
      expect(screen.getByText('Updated the pinned heading copy.')).toBeTruthy()
      const iframe = screen.getByTitle('Automatos Design Canvas Preview') as HTMLIFrameElement
      expect(iframe.getAttribute('srcdoc')).toContain('Brand New Heading From Chat')
    })
  })

  it('discovers EDITMODE tweaks and supports Undo after a chat update', async () => {
    mockApi.designCanvasChat.mockResolvedValue({
      reply: 'Swapped to minimal layout.',
      code: 'function App() { return <div>Minimal v2</div>; }',
      file_path: 'App.jsx',
      changed: true,
      used_llm: true,
      model: 'claude-sonnet-4-6',
    })

    render(<DesignCanvasStudio />)

    // Open Tweaks drawer — initial preset has 5 tweak tokens
    fireEvent.click(screen.getByRole('button', { name: /Tweaks \(5\)/i }))
    expect(screen.getByText('accentColor')).toBeTruthy()
    expect(screen.getByText('cardRadius')).toBeTruthy()

    const textarea = screen.getByLabelText('Tell Auto how to change the canvas')
    fireEvent.change(textarea, { target: { value: 'Simplify' } })
    fireEvent.click(screen.getByLabelText('Send canvas prompt'))

    await waitFor(() => {
      const iframe = screen.getByTitle('Automatos Design Canvas Preview') as HTMLIFrameElement
      expect(iframe.getAttribute('srcdoc')).toContain('Minimal v2')
    })

    // Undo restores original War Room Console snapshot
    fireEvent.click(screen.getByLabelText('Undo'))
    await waitFor(() => {
      const iframe = screen.getByTitle('Automatos Design Canvas Preview') as HTMLIFrameElement
      expect(iframe.getAttribute('srcdoc')).toContain('Cluster War Room')
    })
  })
})
