/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — /dashboards/new, the side menu's "New dashboard", is
 * there only while the workspace has dashboards on, as /dashboards is: opened while they are off, it is the app's
 * normal not-found. While the workspace loads it waits.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'

import { LOADING_DASHBOARDS } from '@/lib/dashboards/labels'

const state = vi.hoisted(() => ({ workspace: null as unknown, isLoading: false, error: null as Error | null }))
const notFound = vi.hoisted(() => vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND')
}))

vi.mock('next/navigation', () => ({ notFound }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/dashboards/page/new-dashboard-home', () => ({ NewDashboardHome: () => <p>a new dashboard</p> }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import NewDashboardPage from '../page'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null })
})

describe('the new dashboard’s page', () => {
  it('shows the new dashboard while dashboards are on', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'owner', dashboards: true }
    render(<NewDashboardPage />)
    expect(screen.getByText('a new dashboard')).toBeInTheDocument()
    expect(notFound).not.toHaveBeenCalled()
  })

  it('is the normal not-found while dashboards are off', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'owner', dashboards: false }
    expect(() => render(<NewDashboardPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
  })

  it('waits while the workspace loads', () => {
    state.isLoading = true
    render(<NewDashboardPage />)
    expect(screen.getByRole('status', { name: LOADING_DASHBOARDS })).toBeInTheDocument()
    expect(screen.queryByText('a new dashboard')).toBeNull()
  })
})
