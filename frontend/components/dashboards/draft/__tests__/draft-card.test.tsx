/**
 * PRD-300 US-213 — a dashboard Auto drafted in an ordinary chat is offered under the reply as a card: its title and
 * one action that opens it through the draft store (on the new dashboard's page, or on its dashboard when it carries one),
 * held with the chat it came from. Only for a manager while the workspace has dashboards on, and only in the workspace
 * the draft was made in (its stamp): under another workspace, or with no stamp, nothing. The draft is held for the
 * workspace it was made in. When opening it would lose another draft that waits unsaved, the person is asked first. The
 * card holds no figure. The workspace is mocked as the neighbouring tests do.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))
const router = vi.hoisted(() => ({ push: vi.fn() }))

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}))
vi.mock('next/navigation', () => ({ useRouter: () => router }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))

import { DASHBOARD_ID } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore, type HeldDraft } from '@/lib/dashboards/draft-store'
import { setLabel } from '@/lib/dashboards/edit'
import { DRAFT_BAND, OPEN_THE_DRAFT } from '@/lib/dashboards/labels'
import { KEEP_THE_DRAFT, REPLACE_HELD_TITLE, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import type { ChatDashboardDraft } from '@/types'

import { DashboardDraftCard } from '../draft-card'
import { DRAFT, FIGURE_WORDS } from './draft-fixtures'

/** The draft as a chat hands it over: stamped with the workspace it was made in. */
const MADE_HERE: ChatDashboardDraft = { ...DRAFT, workspaceId: 'ws-1' }

afterEach(() => {
  cleanup()
  useDraftStore.getState().clear()
  router.push.mockReset()
  workspaceState.workspace.role = 'owner'
  workspaceState.workspace.dashboards = true
  workspaceState.workspace.id = 'ws-1'
})

describe('the draft card in a chat', () => {
  it('offers a manager the draft by its title, and opening it holds it with its chat for the new dashboard’s page', () => {
    render(<DashboardDraftCard draft={MADE_HERE} chatId="chat-3" />)
    const card = screen.getByTestId('dashboard-draft-card')
    expect(card).toHaveTextContent(DRAFT.title)
    expect(card).toHaveTextContent(DRAFT_BAND)
    for (const figure of FIGURE_WORDS) expect(card).not.toHaveTextContent(figure)
    const open = screen.getByRole('link', { name: OPEN_THE_DRAFT })
    expect(open).toHaveAttribute('href', '/dashboards/new')
    fireEvent.click(open)
    expect(useDraftStore.getState().held).toEqual({ workspaceId: 'ws-1', draft: DRAFT, chatId: 'chat-3' })
  })

  it('opens a change on its own dashboard', () => {
    render(<DashboardDraftCard draft={{ ...MADE_HERE, dashboard_id: DASHBOARD_ID }} chatId="chat-3" />)
    expect(screen.getByRole('link', { name: OPEN_THE_DRAFT })).toHaveAttribute('href', `/dashboards/${DASHBOARD_ID}`)
  })

  it('holds a change of its dashboard with the version it was drafted from, which saving it names', () => {
    render(<DashboardDraftCard draft={{ ...MADE_HERE, dashboard_id: DASHBOARD_ID, base_version: 'v-2' }} chatId="chat-3" />)
    fireEvent.click(screen.getByRole('link', { name: OPEN_THE_DRAFT }))
    expect(useDraftStore.getState().held).toEqual({
      workspaceId: 'ws-1',
      draft: { ...DRAFT, dashboard_id: DASHBOARD_ID },
      chatId: 'chat-3',
      baseVersion: 'v-2',
    })
  })

  it('draws nothing for anyone who is not a manager', () => {
    workspaceState.workspace.role = 'member'
    render(<DashboardDraftCard draft={MADE_HERE} chatId="chat-3" />)
    expect(screen.queryByTestId('dashboard-draft-card')).toBeNull()
  })

  it('draws nothing while the workspace has dashboards off', () => {
    workspaceState.workspace.dashboards = false
    render(<DashboardDraftCard draft={MADE_HERE} chatId="chat-3" />)
    expect(screen.queryByTestId('dashboard-draft-card')).toBeNull()
  })

  it('draws nothing once the current workspace is not the one the draft was made in', () => {
    workspaceState.workspace.id = 'ws-2'
    render(<DashboardDraftCard draft={MADE_HERE} chatId="chat-3" />)
    expect(screen.queryByTestId('dashboard-draft-card')).toBeNull()
    expect(screen.queryByRole('link', { name: OPEN_THE_DRAFT })).toBeNull()
  })

  it('draws nothing for a draft that carries no workspace', () => {
    render(<DashboardDraftCard draft={DRAFT} chatId="chat-3" />)
    expect(screen.queryByTestId('dashboard-draft-card')).toBeNull()
  })
})

describe('opening a draft while another waits unsaved', () => {
  /** A change to a dashboard, not saved. */
  const WAITING: HeldDraft = {
    workspaceId: 'ws-1',
    draft: { ...DRAFT, title: 'Support queue', dashboard_id: DASHBOARD_ID },
    chatId: 'chat-1',
    baseVersion: 'v-2',
  }

  function openWith(held: HeldDraft, draft: ChatDashboardDraft = MADE_HERE) {
    useDraftStore.getState().hold(held)
    render(<DashboardDraftCard draft={draft} chatId="chat-3" />)
    fireEvent.click(screen.getByRole('link', { name: OPEN_THE_DRAFT }))
  }

  it('asks first, and Keep the draft changes nothing', async () => {
    openWith(WAITING)
    const question = await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })
    expect(useDraftStore.getState().held).toEqual(WAITING)
    fireEvent.click(within(question).getByRole('button', { name: KEEP_THE_DRAFT }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(useDraftStore.getState().held).toEqual(WAITING)
    expect(router.push).not.toHaveBeenCalled()
  })

  it('holds this one and opens it once the person says Replace it', async () => {
    openWith(WAITING)
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: REPLACE_IT }))
    expect(useDraftStore.getState().held).toEqual({ workspaceId: 'ws-1', draft: DRAFT, chatId: 'chat-3' })
    expect(router.push).toHaveBeenCalledWith('/dashboards/new')
  })

  it('asks before the same dashboard’s draft goes back to how the chat first had it', async () => {
    const changed = { ...DRAFT, document: setLabel(DRAFT.document, 'orders_count', 'Orders, as I have them').message }
    const later: HeldDraft = { workspaceId: 'ws-1', draft: changed, chatId: 'chat-3' }
    openWith(later)
    expect(await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })).toBeInTheDocument()
    expect(useDraftStore.getState().held).toEqual(later)
  })

  it('does not ask when the draft waiting is this one', () => {
    openWith({ workspaceId: 'ws-1', draft: DRAFT, chatId: 'chat-3' })
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(useDraftStore.getState().held?.draft).toEqual(DRAFT)
  })
})
