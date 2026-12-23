/**
 * PRD-300 US-211 — /dashboards is there only while the workspace has dashboards on (`GET /api/workspaces/current` →
 * `dashboards`); opened while they are off, it is the app's normal not-found, as /rooms is. While the workspace loads
 * it waits, and a workspace that failed to load says so.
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
vi.mock('@/components/dashboards/page/dashboards-home', () => ({ DashboardsHome: () => <p>the dashboards</p> }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import DashboardsPage from '../page'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null })
})

describe('the Dashboards page', () => {
  it('shows the dashboards while dashboards are on', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'editor', dashboards: true }
    render(<DashboardsPage />)
    expect(screen.getByText('the dashboards')).toBeInTheDocument()
    expect(notFound).not.toHaveBeenCalled()
  })

  it('is the normal not-found while dashboards are off', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'owner', dashboards: false }
    expect(() => render(<DashboardsPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
  })

  it('is the normal not-found for a workspace that does not say dashboards are on', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'owner' }
    expect(() => render(<DashboardsPage />)).toThrow('NEXT_NOT_FOUND')
  })

  it('waits while the workspace loads, and says when it failed', () => {
    state.isLoading = true
    render(<DashboardsPage />)
    expect(screen.getByRole('status', { name: LOADING_DASHBOARDS })).toBeInTheDocument()
    cleanup()
    state.isLoading = false
    state.error = new Error('boom')
    render(<DashboardsPage />)
    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.queryByText('the dashboards')).toBeNull()
  })
})
