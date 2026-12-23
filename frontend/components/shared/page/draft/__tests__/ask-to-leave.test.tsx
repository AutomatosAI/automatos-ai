/** PRD-315 8.2: a move made from above the page (⌘K) meets the page's own question about its unsaved changes. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: nav.push, replace: vi.fn() }), usePathname: () => '/settings/limits' }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { mayLeaveFor } from '../ask-to-leave'
import { DraftProvider, useDraftPart } from '../draft-registry'
import { LeaveGuard } from '../leave-guard'
import { LeaveScope } from '../leave-scope'

const discard = vi.fn()

function Part({ dirty }: { dirty: boolean }) {
  useDraftPart({ id: 'spend', area: 'spend', label: 'Spend', dirty, save: async () => undefined, discard })
  return null
}

function openPage({ dirty }: { dirty: boolean }) {
  render(
    <LeaveScope>
      <DraftProvider areas={[{ id: 'spend', label: 'Spend' }]}>
        <LeaveGuard name="Limits" samePage={(_from, to) => to === '/settings/limits'} dialogTestId="leave">
          <Part dirty={dirty} />
        </LeaveGuard>
      </DraftProvider>
    </LeaveScope>,
  )
}

beforeEach(() => window.history.replaceState(null, '', '/settings/limits'))
afterEach(() => {
  cleanup()
  nav.push.mockClear()
  discard.mockClear()
})

describe('mayLeaveFor', () => {
  it('is true with nothing unsaved, and leaves no link behind', () => {
    openPage({ dirty: false })
    expect(mayLeaveFor('/tools')).toBe(true)
    expect(document.querySelector('a[href="/tools"]')).toBeNull()
    expect(screen.queryByTestId('leave')).toBeNull()
  })

  it('is false while the page asks, and Discard then makes the move', async () => {
    openPage({ dirty: true })
    expect(mayLeaveFor('/tools?tab=apps')).toBe(false)
    expect(await screen.findByTestId('leave')).toBeInTheDocument()
    expect(nav.push).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: /Discard/ }))
    expect(discard).toHaveBeenCalled()
    expect(nav.push).toHaveBeenCalledWith('/tools?tab=apps')
  })

  it('does not ask about another setting on the same page', () => {
    openPage({ dirty: true })
    expect(mayLeaveFor('/settings/limits#setting-spend')).toBe(true)
  })
})
