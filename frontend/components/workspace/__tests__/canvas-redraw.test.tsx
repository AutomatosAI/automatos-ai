/**
 * The canvas sits beside the chat, which draws again on every chunk of a reply. The open widget may hold a whole
 * document, so it is drawn again only when the workspace changes.
 */
import React from 'react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Widget } from '@/components/widgets/types'
import { useWorkspaceStore } from '@/stores/workspace-store'

const drawn = vi.hoisted(() => ({ widget: 0 }))
vi.mock('@/components/widgets/WidgetWrapper', () => ({
  WidgetWrapper: ({ widget }: { widget: { title: string } }) => {
    drawn.widget += 1
    return <p data-testid="open-widget">{widget.title}</p>
  },
}))
vi.mock('@/components/ui/scroll-area', () => ({
  ScrollArea: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
  ScrollBar: () => null,
}))

import { Canvas } from '../Canvas'

const widget = (id: string) => ({ id, type: 'document', title: `Report ${id}`, data: {} }) as unknown as Widget
const close = () => undefined

function ChatWithCanvas({ words }: { words: string }) {
  return (
    <div>
      <p>{words}</p>
      <Canvas width={800} onClose={close} />
    </div>
  )
}

beforeEach(() => {
  drawn.widget = 0
  localStorage.clear()
  useWorkspaceStore.setState({ widgets: { a: widget('a'), b: widget('b') }, widgetIds: ['a', 'b'], activeWidgetId: 'a' })
})
afterEach(cleanup)

describe('Canvas', () => {
  it('leaves the open widget alone while the reply beside it grows', () => {
    const { rerender } = render(<ChatWithCanvas words="Here" />)
    const first = drawn.widget
    rerender(<ChatWithCanvas words="Here is" />)
    rerender(<ChatWithCanvas words="Here is the report" />)
    expect(screen.getByText('Here is the report')).toBeInTheDocument()
    expect(drawn.widget).toBe(first)
  })

  it('still follows the workspace', () => {
    render(<ChatWithCanvas words="Here" />)
    expect(screen.getByTestId('open-widget')).toHaveTextContent('Report a')
    act(() => useWorkspaceStore.setState({ activeWidgetId: 'b' }))
    expect(screen.getByTestId('open-widget')).toHaveTextContent('Report b')
  })
})
