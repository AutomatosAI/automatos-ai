/**
 * PRD-300 US-218 — /dashboards/components is there only while the workspace has dashboards on (`GET
 * /api/workspaces/current` → `dashboards`); opened while they are off, it is the app's normal not-found, as /rooms
 * is. While the workspace loads it waits, and a workspace that failed to load says so.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'

import { COMPONENTS_LOADING } from '@/lib/dashboards/labels'

const state = vi.hoisted(() => ({ workspace: null as unknown, isLoading: false, error: null as Error | null }))
const notFound = vi.hoisted(() => vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND')
}))

vi.mock('next/navigation', () => ({ notFound }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/dashboards/tiles/components-page/dashboard-components', () => ({
  DashboardComponents: () => <p>the components</p>,
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import DashboardComponentsPage from '../page'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null })
})

describe('the dashboard components page', () => {
  it('shows the components while dashboards are on', () => {
    state.workspace = { id: 'w1', role: 'editor', dashboards: true }
    render(<DashboardComponentsPage />)
    expect(screen.getByText('the components')).toBeInTheDocument()
    expect(notFound).not.toHaveBeenCalled()
  })

  it('is the normal not-found while dashboards are off', () => {
    state.workspace = { id: 'w1', role: 'owner', dashboards: false }
    expect(() => render(<DashboardComponentsPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
  })

  it('is the normal not-found for a workspace that does not say dashboards are on', () => {
    state.workspace = { id: 'w1', role: 'owner' }
    expect(() => render(<DashboardComponentsPage />)).toThrow('NEXT_NOT_FOUND')
  })

  it('waits while the workspace loads, and says when it failed', () => {
    state.isLoading = true
    render(<DashboardComponentsPage />)
    expect(screen.getByRole('status', { name: COMPONENTS_LOADING })).toBeInTheDocument()
    cleanup()
    state.isLoading = false
    state.error = new Error('boom')
    render(<DashboardComponentsPage />)
    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.queryByText('the components')).toBeNull()
  })
})
