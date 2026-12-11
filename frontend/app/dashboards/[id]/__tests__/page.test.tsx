/**
 * PRD-300 US-212 — /dashboards/<id> is there only while the workspace has dashboards on; opened while they are off,
 * it is the app's normal not-found, as /dashboards is. It opens the dashboard its address names.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'

import { LOADING_DASHBOARD } from '@/lib/dashboards/labels'

const state = vi.hoisted(() => ({
  workspace: null as unknown,
  isLoading: false,
  error: null as Error | null,
  params: { id: 'd-1' } as Record<string, string | string[]>,
}))
const notFound = vi.hoisted(() => vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND')
}))

vi.mock('next/navigation', () => ({ notFound, useParams: () => state.params }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/dashboards/open/open-dashboard', () => ({
  OpenDashboard: ({ id }: { id: string }) => <p>dashboard {id}</p>,
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import DashboardPage from '../page'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null, params: { id: 'd-1' } })
})

describe('a dashboard’s page', () => {
  it('opens the dashboard its address names while dashboards are on', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'viewer', dashboards: true }
    render(<DashboardPage />)
    expect(screen.getByText('dashboard d-1')).toBeInTheDocument()
    expect(notFound).not.toHaveBeenCalled()
  })

  it('is the normal not-found while dashboards are off', () => {
    state.workspace = { id: 'w1', name: 'Acme', role: 'owner', dashboards: false }
    expect(() => render(<DashboardPage />)).toThrow('NEXT_NOT_FOUND')
    expect(screen.queryByText('dashboard d-1')).toBeNull()
  })

  it('waits while the workspace loads, and says when it failed', () => {
    state.isLoading = true
    render(<DashboardPage />)
    expect(screen.getByRole('status', { name: LOADING_DASHBOARD })).toBeInTheDocument()
    cleanup()
    state.isLoading = false
    state.error = new Error('boom')
    render(<DashboardPage />)
    expect(screen.getByRole('alert')).toBeInTheDocument()
  })
})
