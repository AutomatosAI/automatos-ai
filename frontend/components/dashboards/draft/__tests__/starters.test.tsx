/**
 * PRD-300 US-211, US-213 and the page at rest (owner's decision of 12 Dec 2026) — a manager's first visit, before any
 * dashboard is saved. The first starting point that comes with a document is drawn full width with today's figures
 * (the draft route, mocked), under one slim line: "This is a starting point.", Save it, Edit it and "Describe a new
 * dashboard". Not the draft band, no Tell Auto bar, no box, and nothing held. Save it makes the dashboard from it,
 * not marked as made by Auto, and opens it; Edit it opens it as a draft (the bar and the band), without Auto. With no
 * starting point that comes with a document, the starting points are cards: one ready without a document hands its
 * sentence to Auto; one not ready shows its line and the way to connect its app. With nothing connected, only the
 * ones that need no app, and the line with Open Tools. A workspace with dashboards opens the first one instead.
 * Anyone who is not a manager has no starting point. Mocks as the neighbouring tests. The starter with a document
 * carries one laid out by width (D23): no title Heading, no Columns.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

import type { DescribeFn } from './draft-fixtures'

const api = vi.hoisted(() => ({
  listDashboards: vi.fn(),
  getDashboardStarters: vi.fn(),
  getDashboardSources: vi.fn(),
  draftDashboard: vi.fn(),
  makeDashboard: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))
const describeTurn = vi.hoisted(() => vi.fn<DescribeFn>())
const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => router, usePathname: () => '/dashboards' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      {actions}
    </header>
  ),
}))
vi.mock('@/lib/dashboards/describe', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/dashboards/describe')>()),
  describeDashboard: describeTurn,
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./draft-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { BY_WIDTH_DOCUMENT, DASHBOARD_ID, RECORD } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import {
  CONNECT_AN_APP,
  DRAFT,
  OPEN_TOOLS,
  SAVE_DASHBOARD,
  STARTERS_LINE,
  START_FROM_CONNECTED,
  START_FROM_THIS,
  WHAT_TO_SEE,
  appNotConnected,
  connectApp,
  fromApps,
  starterClosed,
} from '@/lib/dashboards/labels'
import { REPLACE_HELD_TITLE, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import { DESCRIBE_A_NEW_DASHBOARD, EDIT_IT, SAVE_IT, STARTING_POINT } from '@/lib/dashboards/labels-at-rest'
import { TELL_AUTO } from '@/lib/dashboards/labels-tell-auto'
import type { Starter } from '@/lib/dashboards/types'
import { toolsAppPath } from '@/lib/tools/links'

import { DashboardsHome } from '../../page/dashboards-home'
import { useSavedOutcomeStore } from '../saved-outcome'
import { DRAFT as CHANGE, FIGURE, draftAnswerOf, holdTurn, savedChange, settled } from './draft-fixtures'

const AGENTS: Starter = {
  key: 'agents_week',
  title: 'Your agents, the last 7 days',
  described_as: 'Tasks finished, Deliverables, what waits for you, and spend.',
  apps: [],
  ready: true,
  document: BY_WIDTH_DOCUMENT,
}
const SHOP: Starter = {
  key: 'shop_week',
  title: 'Shop this week',
  described_as: 'Orders, sales and refunds this week, and what sold best.',
  apps: [{ app: 'SHOP', label: 'Shop', connected: true }],
  ready: true,
  document: null,
}
const SUPPORT: Starter = {
  key: 'support_queue',
  title: 'Support queue',
  described_as: 'Open tickets, the oldest first.',
  apps: [{ app: 'SUPPORTDESK', label: 'Support desk', connected: false }],
  ready: false,
  document: null,
}

function renderPage() {
  return renderWithQuery(<DashboardsHome />)
}

function card(title: string): HTMLElement {
  const item = screen.getByRole('heading', { name: title }).closest('li')
  if (item === null) throw new Error(`no card for ${title}`)
  return item
}

async function line(): Promise<HTMLElement> {
  return screen.findByRole('region', { name: STARTING_POINT })
}

beforeEach(() => {
  api.listDashboards.mockResolvedValue([])
  api.getDashboardStarters.mockResolvedValue([AGENTS, SHOP, SUPPORT])
  api.getDashboardSources.mockResolvedValue({ apps: [{ app: 'SHOP', label: 'Shop', read_actions: 3 }] })
  api.draftDashboard.mockResolvedValue(draftAnswerOf())
})

afterEach(async () => {
  cleanup()
  // A test may end while a turn is open: the unmount stops it, and its ending runs before the store is cleared.
  await settled()
  for (const mock of Object.values(api)) mock.mockReset()
  describeTurn.mockReset()
  router.push.mockReset()
  router.replace.mockReset()
  useDraftStore.getState().clear()
  useSavedOutcomeStore.getState().clear()
  workspaceState.workspace.role = 'owner'
})

describe('a manager’s first visit', () => {
  it('draws the first starting point with a document full width with today’s figures, under its slim line, and holds nothing', async () => {
    renderPage()
    const slim = await line()
    expect(slim).toHaveTextContent(STARTING_POINT)
    expect(within(slim).getByRole('button', { name: EDIT_IT })).toBeEnabled()
    expect(within(slim).getByRole('link', { name: DESCRIBE_A_NEW_DASHBOARD })).toHaveAttribute('href', '/dashboards/new')
    expect(screen.getByRole('heading', { name: AGENTS.title })).toBeInTheDocument()
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledWith(BY_WIDTH_DOCUMENT, undefined)
    await waitFor(() => expect(within(slim).getByRole('button', { name: SAVE_IT })).toBeEnabled())
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
    expect(screen.queryByLabelText(WHAT_TO_SEE)).toBeNull()
    expect(screen.queryByRole('heading', { name: START_FROM_CONNECTED })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
    expect(describeTurn).not.toHaveBeenCalled()
  })

  it('Save it makes the dashboard from it as drawn, not marked as made by Auto, and opens it', async () => {
    api.makeDashboard.mockResolvedValue(savedChange('managers', false))
    renderPage()
    const save = within(await line()).getByRole('button', { name: SAVE_IT })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    await waitFor(() => expect(api.makeDashboard).toHaveBeenCalled())
    expect(api.makeDashboard.mock.calls[0][0]).toMatchObject({ title: AGENTS.title, described_as: AGENTS.described_as, made_by_auto: false })
    await waitFor(() => expect(router.push).toHaveBeenCalledWith('/dashboards/d-new'))
  })

  it('Edit it opens it as a draft, without Auto: the Tell Auto bar and the band, and its save is not marked as made by Auto', async () => {
    api.makeDashboard.mockResolvedValue(savedChange('managers', false))
    renderPage()
    fireEvent.click(within(await line()).getByRole('button', { name: EDIT_IT }))
    expect(await screen.findByLabelText(TELL_AUTO)).toBeInTheDocument()
    expect(useDraftStore.getState().held?.draft.document).toEqual(BY_WIDTH_DOCUMENT)
    const band = await screen.findByRole('region', { name: DRAFT })
    expect(describeTurn).not.toHaveBeenCalled()
    const save = within(band).getByRole('button', { name: SAVE_DASHBOARD })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    await waitFor(() => expect(api.makeDashboard).toHaveBeenCalled())
    expect(api.makeDashboard.mock.calls[0][0]).toMatchObject({ title: AGENTS.title, made_by_auto: false })
  })

  it('Save it leaves a change that waits for a dashboard as it is', async () => {
    const waiting = { workspaceId: 'ws-1', draft: { ...CHANGE, dashboard_id: DASHBOARD_ID }, chatId: null, baseVersion: 'v-2' }
    useDraftStore.getState().hold(waiting)
    api.makeDashboard.mockResolvedValue(savedChange('managers', false))
    renderPage()
    const save = within(await line()).getByRole('button', { name: SAVE_IT })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    await waitFor(() => expect(router.push).toHaveBeenCalledWith('/dashboards/d-new'))
    expect(useDraftStore.getState().held).toEqual(waiting)
  })

  it('Edit it asks before it replaces a change that waits for a dashboard', async () => {
    const waiting = { workspaceId: 'ws-1', draft: { ...CHANGE, dashboard_id: DASHBOARD_ID }, chatId: null, baseVersion: 'v-2' }
    useDraftStore.getState().hold(waiting)
    renderPage()
    fireEvent.click(within(await line()).getByRole('button', { name: EDIT_IT }))
    const question = await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })
    expect(useDraftStore.getState().held).toEqual(waiting)
    fireEvent.click(within(question).getByRole('button', { name: REPLACE_IT }))
    await waitFor(() => expect(useDraftStore.getState().held?.draft.document).toEqual(BY_WIDTH_DOCUMENT))
    expect(useDraftStore.getState().held?.draft.dashboard_id).toBeNull()
  })

  it('with nothing connected draws one that needs no app, with the line and Open Tools', async () => {
    api.getDashboardSources.mockResolvedValue({ apps: [] })
    renderPage()
    expect(await screen.findByText(`${CONNECT_AN_APP}.`)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: AGENTS.title })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: SHOP.title })).toBeNull()
    expect(screen.queryByRole('heading', { name: SUPPORT.title })).toBeNull()
    expect(within(screen.getByTestId('connect-an-app')).getByRole('link', { name: OPEN_TOOLS })).toHaveAttribute('href', '/tools')
  })
})

describe('a first visit with no starting point that comes with a document', () => {
  beforeEach(() => {
    api.getDashboardStarters.mockResolvedValue([SHOP, SUPPORT])
  })

  it('offers the starting points as cards, with the line that nothing is saved until it is saved', async () => {
    renderPage()
    expect(await screen.findByRole('heading', { name: START_FROM_CONNECTED })).toBeInTheDocument()
    expect(screen.getByText(STARTERS_LINE)).toBeInTheDocument()
    expect(within(card(SHOP.title)).getByText(fromApps(['Shop']))).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: STARTING_POINT })).toBeNull()
  })

  it('hands a ready one without a document to Auto as its sentence', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    await screen.findByRole('heading', { name: SHOP.title })
    fireEvent.click(within(card(SHOP.title)).getByRole('button', { name: START_FROM_THIS }))
    expect(turn.requests()).toEqual([{ sentence: SHOP.described_as, chatId: null }])
    // The dashboard being described takes the page: the sentence is on the answer card while Auto works.
    expect(await screen.findByTestId('card-sentence')).toHaveTextContent(SHOP.described_as)
    expect(screen.queryByLabelText(WHAT_TO_SEE)).toBeNull()
  })

  it('shows one that is not ready with its line and the way to connect its app, and no way to start it', async () => {
    renderPage()
    await screen.findByRole('heading', { name: SUPPORT.title })
    const closed = card(SUPPORT.title)
    expect(closed).toHaveTextContent(starterClosed(SUPPORT.title, ['Support desk']))
    expect(closed).toHaveTextContent(appNotConnected('Support desk'))
    expect(within(closed).getByRole('link', { name: connectApp('Support desk') })).toHaveAttribute('href', toolsAppPath('SUPPORTDESK'))
    expect(within(closed).queryByRole('button', { name: START_FROM_THIS })).toBeNull()
  })
})

describe('who is offered them', () => {
  it('offers none to a workspace that has dashboards: the first of them opens instead', async () => {
    api.listDashboards.mockResolvedValue([{ ...RECORD, shown: true, waiting: false, can_approve: false }])
    renderPage()
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith(`/dashboards/${RECORD.id}`))
    expect(screen.queryByRole('region', { name: STARTING_POINT })).toBeNull()
    expect(api.getDashboardStarters).not.toHaveBeenCalled()
  })

  it('gives anyone who is not a manager no box and no starting point, and asks the server for neither', async () => {
    workspaceState.workspace.role = 'member'
    renderPage()
    await waitFor(() => expect(api.listDashboards).toHaveBeenCalled())
    await screen.findByTestId('nothing-shared')
    expect(screen.queryByLabelText(WHAT_TO_SEE)).toBeNull()
    expect(screen.queryByRole('region', { name: STARTING_POINT })).toBeNull()
    expect(api.getDashboardStarters).not.toHaveBeenCalled()
    expect(api.getDashboardSources).not.toHaveBeenCalled()
  })
})
