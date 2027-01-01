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

import { PdlcAppPage } from '../front/app-page'
import { PdlcCompoundQueue } from '../pdlc-compound-queue'
import { PdlcBlueprintPanel } from '../pdlc-blueprint-panel'
import { PdlcClustersPanel } from '../pdlc-clusters-panel'
import { PdlcDeployTargetsPanel } from '../pdlc-deploy-targets-panel'
import { PdlcEnvironmentsPanel } from '../pdlc-environments-panel'
import { answers, APP_CHECKABLE, appPageRoutes, STATUS_ON } from './support/pdlc-fixtures'

function answer(path: string): unknown {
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
  const ACTIONS = ['Run main baseline', 'Edit']
  const LINKS = ['Check a change', 'Build something new']
  const open = async () => {
    api.get.mockImplementation(answers(appPageRoutes()))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
    await screen.findByRole('heading', { level: 1, name: APP_CHECKABLE.name })
  }

  it('is told so, and is offered nothing they would be refused', async () => {
    member.role = 'viewer'
    await open()
    expect(screen.getByTestId('read-only-line').textContent).toContain('Ask an owner or admin for editor access.')
    ACTIONS.forEach((name) => expect(screen.queryByRole('button', { name })).toBeNull())
    LINKS.forEach((name) => expect(screen.queryByRole('link', { name })).toBeNull())
    expect(screen.queryByLabelText(/^Baseline/)).toBeNull()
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
    await open()
    ACTIONS.forEach((name) => expect(screen.getByRole('button', { name })).toBeTruthy())
    LINKS.forEach((name) => expect(screen.getByRole('link', { name })).toBeTruthy())
    expect(screen.queryByTestId('read-only-line')).toBeNull()
  })
})

describe('the lessons', () => {
  it('keep the filters when a filtered list cannot load, so another can be tried', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path.includes('decision=REJECT')) throw Object.assign(new Error('Internal Server Error'), { status: 500 })
      return { items: [], total: 0 }
    })
    render(<PdlcCompoundQueue />)
    await screen.findByTestId('pdlc-compound-queue-empty')
    fireEvent.click(screen.getByRole('button', { name: 'Turned down by the checks' }))
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.queryByTestId('pdlc-compound-queue-empty')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'All' }))
    expect(await screen.findByTestId('pdlc-compound-queue-empty')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
  })

  it('keep a reason that was typed when the answer could not be saved', async () => {
    const learning = {
      id: 'l-1', title: 'Retry uploads', statement: 'Retry once.', kind: 'invariant', status: 'pending', decision: 'ACCEPT',
      target_artifact: 'AGENTS.md', conflicting_rule_ids: [], stale_paths: [], stage_b1_decision: 'ACCEPT', stage_b2_nli: null,
    }
    api.get.mockResolvedValue({ items: [learning], total: 1 })
    render(<PdlcCompoundQueue />)
    fireEvent.change(await screen.findByLabelText('Reason for Retry uploads'), { target: { value: 'We already do' } })
    api.post.mockRejectedValueOnce(Object.assign(new Error('Internal Server Error'), { status: 500 }))
    fireEvent.click(screen.getByRole('button', { name: 'Drop' }))
    expect((await screen.findByRole('alert')).textContent).toContain('It was not dropped')
    expect(screen.getByLabelText<HTMLInputElement>('Reason for Retry uploads').value).toBe('We already do')
  })
})
