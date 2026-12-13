/**
 * PRD-300 (owner's decision of 13 Dec 2026; the lead's rulings 3 and 4) — the dashboard tile Auto drew in the chat:
 * - its figures are read through the draft route only once it is in view, once across renders and across two cards of
 *   the same document, and drawn by the dashboards' surface (a stand-in here that draws the figure it was handed);
 * - a card that reads a connected app, a day after the reply, waits for "Show the figures": one press, one read;
 * - a refusal is the server's sentence with no "Add to a dashboard"; a failed read offers to try again;
 * - someone who is not an owner or admin, or a workspace with dashboards off, reads the one-line notice, and nothing is
 *   asked of the server;
 * - a card that mounts again (another chat and back, the streamed reply swapped for the saved one) never repeats a
 *   failed read without a press, nor reads fresh figures again; stale figures are read once in view, as the rule says,
 *   except for a connected app's card past a day, which waits for a press.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { QueryClient } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ draftDashboard: vi.fn(), listDashboards: vi.fn(), getDashboard: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
  isLoading: false,
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./card-test-support')
  return { DashboardSurface: StandInSurface }
})

import { APP_CARD, BOARD_CARD, CARD_FIGURE, cardAnswer } from '@/lib/dashboards/__tests__/card-fixtures'
import { refusal } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import {
  ADD_TO_A_DASHBOARD,
  CHAT_CARD_NOTICE,
  FIGURES_ON_ASKING,
  FIGURES_WHEN_SHOWN,
  READING_THE_FIGURES,
  SHOW_THE_FIGURES,
  TRY_AGAIN,
} from '@/lib/dashboards/labels-chat-card'
import { dashboardKeys } from '@/hooks/use-dashboards'
import { cardKeyOf } from '@/hooks/use-dashboard-card-figures'
import { CARD_FIGURES_STALE_MS } from '@/lib/dashboards/card-reads'
import type { TurnDashboardCard } from '@/types'

import { DashboardTileCard } from '../dashboard-tile-card'
import { FakeObserver, forgetObservers, newClient, scrollIntoView, wrapperOf } from './card-test-support'

const DAY = 24 * 60 * 60_000
const MINUTE = 60_000
const ago = (ms: number) => new Date(Date.now() - ms).toISOString()

function renderCard(card: TurnDashboardCard = BOARD_CARD, repliedAt?: string) {
  const client = newClient()
  const view = render(<DashboardTileCard card={card} chatId="chat-1" repliedAt={repliedAt} />, { wrapper: wrapperOf(client) })
  return { ...view, client }
}

/** The card mounted on `client`: a card that mounts again (another chat and back) keeps the same query client. */
function mountOn(client: QueryClient, card: TurnDashboardCard = BOARD_CARD, repliedAt?: string) {
  return render(<DashboardTileCard card={card} chatId="chat-1" repliedAt={repliedAt} />, { wrapper: wrapperOf(client) })
}

/** The card's figures already cached on `client`, read `age` ago. */
function cached(client: QueryClient, card: TurnDashboardCard, age: number) {
  client.setQueryData(dashboardKeys.card('ws-1', cardKeyOf(card.document)), cardAnswer(card), { updatedAt: Date.now() - age })
}

beforeEach(() => {
  vi.stubGlobal('IntersectionObserver', FakeObserver)
  Object.values(api).forEach((fn) => fn.mockReset())
  api.draftDashboard.mockImplementation((document) => Promise.resolve({ ...cardAnswer(BOARD_CARD), document }))
  api.listDashboards.mockResolvedValue([])
  Object.assign(workspaceState.workspace, { id: 'ws-1', role: 'owner', dashboards: true })
  workspaceState.isLoading = false
})
afterEach(() => {
  cleanup()
  forgetObservers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('a card of core reads', () => {
  it('asks nothing before it is in view, then reads its figures once and draws them with its title', async () => {
    const { rerender } = renderCard()
    expect(screen.getByText(FIGURES_WHEN_SHOWN)).toBeInTheDocument()
    expect(screen.getByTestId('dashboard-tile-card')).toHaveTextContent(BOARD_CARD.title)
    expect(api.draftDashboard).not.toHaveBeenCalled()

    scrollIntoView()

    expect(await screen.findByTestId('card-figure')).toHaveTextContent(String(CARD_FIGURE))
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
    expect(api.draftDashboard).toHaveBeenCalledWith(BOARD_CARD.document)
    rerender(<DashboardTileCard card={BOARD_CARD} chatId="chat-1" />)
    scrollIntoView()
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: ADD_TO_A_DASHBOARD })).toBeInTheDocument()
  })

  it('reads on view however old the reply is', async () => {
    renderCard(BOARD_CARD, ago(30 * DAY))
    scrollIntoView()
    expect(await screen.findByTestId('card-figure')).toBeInTheDocument()
  })

  it('says it is reading the figures while the read runs', () => {
    api.draftDashboard.mockReturnValue(new Promise(() => undefined))
    renderCard()
    scrollIntoView()
    expect(screen.getByLabelText(READING_THE_FIGURES)).toBeInTheDocument()
  })

  it('two cards of the same document share one read', async () => {
    const client = newClient()
    render(
      <>
        <DashboardTileCard card={BOARD_CARD} chatId="chat-1" />
        <DashboardTileCard card={BOARD_CARD} chatId="chat-1" />
      </>,
      { wrapper: wrapperOf(client) },
    )
    scrollIntoView()
    await waitFor(() => expect(screen.getAllByTestId('card-figure')).toHaveLength(2))
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
  })
})

describe('a card that reads a connected app', () => {
  it('reads on view within a day of the reply', async () => {
    renderCard(APP_CARD, ago(DAY - MINUTE))
    scrollIntoView()
    await waitFor(() => expect(api.draftDashboard).toHaveBeenCalledTimes(1))
  })

  it('a day after the reply, waits for Show the figures even in view: one press, one read', async () => {
    renderCard(APP_CARD, ago(DAY + MINUTE))
    scrollIntoView()
    expect(screen.getByText(FIGURES_ON_ASKING)).toBeInTheDocument()
    expect(screen.getByTestId('dashboard-tile-card')).toHaveAttribute('data-reads', 'on_press')
    expect(api.draftDashboard).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: SHOW_THE_FIGURES }))

    expect(await screen.findByTestId('card-figure')).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
    expect(api.draftDashboard).toHaveBeenCalledWith(APP_CARD.document)
  })
})

describe('a read that does not draw', () => {
  it("a refusal is the server's sentence, with no Add to a dashboard", async () => {
    api.draftDashboard.mockRejectedValue(refusal(422, 'The app this tile reads is no longer connected.'))
    renderCard()
    scrollIntoView()
    expect(await screen.findByRole('alert')).toHaveTextContent('The app this tile reads is no longer connected.')
    expect(screen.queryByRole('button', { name: ADD_TO_A_DASHBOARD })).toBeNull()
    expect(screen.queryByRole('button', { name: TRY_AGAIN })).toBeNull()
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
  })

  it('a failed read is not repeated by itself, and Try again reads once more', async () => {
    api.draftDashboard.mockRejectedValueOnce(refusal(503, 'The figures could not be read.'))
    renderCard()
    scrollIntoView()
    fireEvent.click(await screen.findByRole('button', { name: TRY_AGAIN }))
    expect(await screen.findByTestId('card-figure')).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledTimes(2)
  })
})

describe('a card that mounts again', () => {
  it('never reads again after a failed read, in view or not, until Try again is pressed', async () => {
    api.draftDashboard.mockRejectedValueOnce(refusal(503, 'The figures could not be read.'))
    const client = newClient()
    const first = mountOn(client)
    scrollIntoView()
    await screen.findByRole('button', { name: TRY_AGAIN })
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)

    first.unmount()
    forgetObservers()
    mountOn(client)
    scrollIntoView()
    const tryAgain = await screen.findByRole('button', { name: TRY_AGAIN })
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)

    fireEvent.click(tryAgain)
    expect(await screen.findByTestId('card-figure')).toHaveTextContent(String(CARD_FIGURE))
    expect(api.draftDashboard).toHaveBeenCalledTimes(2)
  })

  it('a card that never read still reads on its first view after a remount', async () => {
    const client = newClient()
    mountOn(client).unmount()
    forgetObservers()
    mountOn(client)
    expect(api.draftDashboard).not.toHaveBeenCalled()
    scrollIntoView()
    expect(await screen.findByTestId('card-figure')).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
  })

  it('does not read again with fresh figures cached', async () => {
    const client = newClient()
    const first = mountOn(client)
    scrollIntoView()
    await screen.findByTestId('card-figure')
    first.unmount()
    forgetObservers()

    mountOn(client)
    expect(screen.getByTestId('card-figure')).toHaveTextContent(String(CARD_FIGURE))
    scrollIntoView()
    await waitFor(() => expect(screen.getByTestId('card-figure')).toBeInTheDocument())
    expect(api.draftDashboard).toHaveBeenCalledTimes(1)
  })

  it('reads stale figures once in view: a card of core reads, and a connected app’s within a day', async () => {
    for (const [card, repliedAt] of [[BOARD_CARD, ago(30 * DAY)], [APP_CARD, ago(DAY - MINUTE)]] as const) {
      api.draftDashboard.mockClear()
      const client = newClient()
      cached(client, card, CARD_FIGURES_STALE_MS + MINUTE)
      const view = mountOn(client, card, repliedAt)
      expect(api.draftDashboard).not.toHaveBeenCalled()
      scrollIntoView()
      await waitFor(() => expect(api.draftDashboard).toHaveBeenCalledTimes(1))
      view.unmount()
      forgetObservers()
    }
  })

  it('a connected app’s card past a day waits for a press even with stale figures cached', () => {
    const client = newClient()
    cached(client, APP_CARD, CARD_FIGURES_STALE_MS + MINUTE)
    mountOn(client, APP_CARD, ago(DAY + MINUTE))
    scrollIntoView()
    expect(screen.getByTestId('dashboard-tile-card')).toHaveAttribute('data-reads', 'on_press')
    expect(api.draftDashboard).not.toHaveBeenCalled()
  })
})

describe('who sees the card', () => {
  it.each([
    ['an editor', { role: 'editor' }],
    ['a member', { role: 'member' }],
    ['an owner while dashboards are off', { dashboards: false }],
  ])('%s reads the one-line notice, and nothing is asked', (_who, change) => {
    Object.assign(workspaceState.workspace, change)
    renderCard()
    scrollIntoView()
    expect(screen.getByTestId('dashboard-card-notice')).toHaveTextContent(CHAT_CARD_NOTICE)
    expect(screen.queryByTestId('dashboard-tile-card')).toBeNull()
    expect(api.draftDashboard).not.toHaveBeenCalled()
    expect(api.listDashboards).not.toHaveBeenCalled()
  })

  it('an admin sees the card', () => {
    workspaceState.workspace.role = 'admin'
    renderCard()
    expect(screen.getByTestId('dashboard-tile-card')).toBeInTheDocument()
  })

  it('nothing is drawn while the workspace is still loading', () => {
    Object.assign(workspaceState, { workspace: null, isLoading: true })
    try {
      const { container } = renderCard()
      expect(container).toBeEmptyDOMElement()
    } finally {
      Object.assign(workspaceState, { workspace: { id: 'ws-1', name: 'Acme', role: 'owner', dashboards: true }, isLoading: false })
    }
  })
})
