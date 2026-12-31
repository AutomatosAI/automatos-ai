/** What someone who is not an engineer meets on the PDLC pages: failed loads, their role, and what they typed. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const member = vi.hoisted(() => ({ role: 'admin' as 'admin' | 'editor' | 'viewer' }))
const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => window.location.pathname,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: member.role } }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  PlacementSlot: () => null,
  usePlacementBase: () => 'classic',
}))

import { PdlcAppsView } from '../pdlc-apps-view'
import { PdlcBlueprintPanel } from '../pdlc-blueprint-panel'
import { PdlcClustersPanel } from '../pdlc-clusters-panel'
import { PdlcDeployTargetsPanel } from '../pdlc-deploy-targets-panel'
import { PdlcEnvironmentsPanel } from '../pdlc-environments-panel'

const APP = {
  id: 'app-1',
  name: 'Checkout',
  repository: 'acme/checkout',
  folder: '',
  default_branch: 'main',
  level: 'checkable',
  sensitive_paths: [],
  main_baseline: null,
}

function answer(path: string): unknown {
  if (path === '/api/v1/pdlc/apps') return { items: [APP], total: 1 }
  if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
  if (path === '/api/v1/pdlc/approval-policy') return { policy: 'separate', is_default: true, sensitive_approvals_needed: 2 }
  if (path.endsWith('/protection')) return { status: 'protected', protected: true, missing_reasons: [] }
  if (path === '/api/v1/pdlc/github-link') return { linked: false, link: null }
  if (path.includes('/environments')) return { environments: [] }
  if (path.includes('/blueprints')) return { blueprints: [] }
  if (path.startsWith('/api/v1/pdlc/deploy-targets')) return { targets: [], providers: [] }
  if (path.startsWith('/api/v1/pdlc/clusters')) return { clusters: [], total: 0 }
  return { items: [], total: 0 }
}

beforeEach(() => {
  member.role = 'admin'
  Object.values(api).forEach((call) => call.mockReset())
  api.get.mockImplementation(async (path: string) => answer(path))
  window.history.replaceState(null, '', '/pdlc')
})
afterEach(cleanup)

describe('a list that could not load', () => {
  const down = Object.assign(new Error('Internal Server Error'), { status: 500 })

  it.each([
    ['environments', () => <PdlcEnvironmentsPanel appId="app-1" appName="Checkout" canManage />, /No environments/],
    ['blueprints', () => <PdlcBlueprintPanel appId="app-1" canManage />, /No .*blueprints|0 configured/],
    ['deploy targets', () => <PdlcDeployTargetsPanel canManage />, /No deploy(ment)? targets|No .* connected/i],
    ['clusters', () => <PdlcClustersPanel canManage />, /No .*clusters?.*(connected|registered)/i],
  ])('says so for %s, never that there are none, and loads on Try again', async (_name, panel, empty) => {
    api.get.mockRejectedValue(down)
    render(panel())
    const [again] = await screen.findAllByRole('button', { name: 'Try again' })
    expect(screen.queryByText(empty)).toBeNull()
    expect(screen.queryByText('(0)')).toBeNull()
    expect(screen.queryByRole('button', { name: /Apply 3-Stage Preset/ })).toBeNull()

    api.get.mockImplementation(async (path: string) => answer(path))
    fireEvent.click(again)
    expect((await screen.findAllByText(empty)).length).toBeGreaterThan(0)
  })

  it('treats an answer without the list as one that failed', async () => {
    api.get.mockResolvedValue({})
    render(<PdlcEnvironmentsPanel appId="app-1" appName="Checkout" canManage />)
    expect((await screen.findByRole('alert')).textContent).toContain('Could not load the environments for Checkout.')
    expect(screen.queryByText(/No environments/)).toBeNull()
  })
})

describe('someone who may only look', () => {
  const ACTIONS = ['Connect app', 'Edit']

  it('is told so, and is offered nothing they would be refused', async () => {
    member.role = 'viewer'
    window.history.replaceState(null, '', '/pdlc?open=connect')
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    expect(screen.getByTestId('read-only-line').textContent).toContain('Ask a workspace admin for editor access.')
    ACTIONS.forEach((name) => expect(screen.queryByRole('button', { name })).toBeNull())
    expect(screen.queryByText('Prove a pull request')).toBeNull()
    expect(screen.queryByLabelText(/^Baseline/)).toBeNull()
    expect(screen.queryByTestId('pdlc-app-editor-anchor')).toBeNull()
    expect(screen.queryByText(/Apply the 3-stage preset/)).toBeNull()
  })

  it('is not offered a connection test the server keeps for admins', async () => {
    const target = { id: 't-1', name: 'Shop site', kind: 'cloud_hosting', provider: 'google_firebase_hosting', status: 'connected' }
    api.get.mockImplementation(async (path: string) =>
      path.startsWith('/api/v1/pdlc/deploy-targets') ? { targets: [target], providers: [] } : answer(path))
    const { rerender } = render(<PdlcDeployTargetsPanel canManage={false} />)
    await screen.findByText('Shop site')
    expect(screen.queryByRole('button', { name: 'Test connection' })).toBeNull()
    rerender(<PdlcDeployTargetsPanel canManage />)
    expect(screen.getByRole('button', { name: 'Test connection' })).toBeTruthy()
  })

  it('an editor still gets every one of them', async () => {
    member.role = 'editor'
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    ACTIONS.forEach((name) => expect(screen.getByRole('button', { name })).toBeTruthy())
    expect(screen.getByText('Prove a pull request')).toBeTruthy()
    expect(screen.queryByTestId('read-only-line')).toBeNull()
  })
})

describe('changing tab', () => {
  const tab = (name: RegExp) => screen.getByRole('tab', { name })
  const open = (name: RegExp) => {
    fireEvent.mouseDown(tab(name))
    fireEvent.click(tab(name))
  }

  it('keeps what was typed, and the address follows without a page change', async () => {
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    const link = 'https://github.com/acme/checkout/pull/42'
    const box = () => screen.getByPlaceholderText<HTMLInputElement>(/github\.com.*pull/i)
    fireEvent.change(box(), { target: { value: link } })

    open(/Deploy Targets/)
    await waitFor(() => expect(window.location.pathname).toBe('/pdlc/targets'))
    open(/^Apps/)
    await waitFor(() => expect(window.location.pathname).toBe('/pdlc'))
    expect(box().value).toBe(link)
  })

  it('keeps the filters when a filtered list cannot load, so another can be tried', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (!path.startsWith('/api/v1/pdlc/compound')) return answer(path)
      if (path.includes('decision=REJECT')) throw Object.assign(new Error('Internal Server Error'), { status: 500 })
      return { items: [], total: 0 }
    })
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    open(/Compound/)
    await screen.findByTestId('pdlc-compound-queue-empty')
    fireEvent.click(screen.getByRole('button', { name: 'REJECT' }))
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.queryByTestId('pdlc-compound-queue-empty')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'All' }))
    expect(await screen.findByTestId('pdlc-compound-queue-empty')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
  })

  it('opens Apps for a tab that does not exist, whatever its name', async () => {
    window.history.replaceState(null, '', '/pdlc?tab=constructor')
    render(<PdlcAppsView />)
    expect(await screen.findByText('Checkout')).toBeTruthy()
    expect(screen.getByRole('tab', { selected: true }).textContent).toMatch(/^Apps/)
    window.history.replaceState(null, '', '/pdlc')
  })

  it('keeps a reason half typed on a learning, and reads the list again', async () => {
    const learning = {
      id: 'l-1', title: 'Retry uploads', statement: 'Retry once.', kind: 'invariant', status: 'pending', decision: 'ACCEPT',
      target_artifact: 'AGENTS.md', conflicting_rule_ids: [], stale_paths: [], stage_b1_decision: 'ACCEPT', stage_b2_nli: null,
    }
    api.get.mockImplementation(async (path: string) =>
      path.startsWith('/api/v1/pdlc/compound') ? { items: [learning], total: 1 } : answer(path))
    const reads = () => api.get.mock.calls.filter(([path]) => String(path).startsWith('/api/v1/pdlc/compound')).length
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    open(/Compound/)
    fireEvent.change(await screen.findByLabelText('Reason for Retry uploads'), { target: { value: 'We already do' } })
    const before = reads()
    open(/^Apps/)
    open(/Compound/)
    await waitFor(() => expect(reads()).toBe(before + 1))
    expect(screen.getByLabelText<HTMLInputElement>('Reason for Retry uploads').value).toBe('We already do')
  })

  it('loads a tab only once it is opened', async () => {
    render(<PdlcAppsView />)
    await screen.findByText('Checkout')
    const asked = () => api.get.mock.calls.some(([path]) => String(path).startsWith('/api/v1/pdlc/deploy-targets'))
    expect(asked()).toBe(false)
    open(/Deploy Targets/)
    await waitFor(() => expect(asked()).toBe(true))
  })
})
