/**
 * The floating button is on every page, and its panel is closed on all of them: the panel's code stays away from the
 * page's own load, and is there before the click once the pointer reaches the button.
 */
import React from 'react'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const panel = vi.hoisted(() => ({ fetched: 0 }))
vi.mock('../chat-widget-panel', () => {
  panel.fetched += 1
  return { ChatWidgetPanel: () => <p>The panel</p> }
})
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
  AnimatePresence: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
}))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: null }) }))
vi.mock('@/hooks/use-bug-report-api', () => ({ useSubmitBugReport: () => ({ mutate: vi.fn() }) }))

import { AutoWidget } from '../chat-widget'

describe("the panel of Auto's floating button", () => {
  it('is fetched when the pointer reaches the button, and then opens on the click with nothing in between', async () => {
    render(<AutoWidget />)
    const button = screen.getByRole('button', { name: 'Ask Auto' })
    expect(panel.fetched).toBe(0)

    fireEvent.pointerEnter(button)
    await vi.waitFor(() => expect(panel.fetched).toBe(1))
    // The file is there; let the button take it in.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    fireEvent.click(button)
    expect(screen.getByText('The panel')).toBeInTheDocument()
    expect(screen.queryByRole('status', { name: 'Opening Auto' })).toBeNull()
  })
})
