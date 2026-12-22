/**
 * PRD-300 (owner's decision of 13 Dec 2026) — "Add to a dashboard" on a tile in the chat. The tile joins an existing
 * dashboard, or a new one, as an UNSAVED change: held in Data's draft store with its chat, and the dashboard opened.
 * Nothing is ever saved here. When a draft is waiting elsewhere the person is asked first; keeping it changes nothing.
 * A dashboard with no version shown, one that cannot be read, or a merge refused says why, and nothing is held.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  draftDashboard: vi.fn(),
  listDashboards: vi.fn(),
  getDashboard: vi.fn(),
  saveDashboardVersion: vi.fn(),
  makeDashboard: vi.fn(),
}))
const router = vi.hoisted(() => ({ push: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
  isLoading: false,
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => router }))

import { APP_CARD, APP_TILE } from '@/lib/dashboards/__tests__/card-fixtures'
import { DASHBOARD_ID, RECORD, SHOWN_VERSION, WORKED_DOCUMENT, readAnswer } from '@/lib/dashboards/__tests__/fixtures'
import { addCardTo, cardAsNewDraft } from '@/lib/dashboards/card-merge'
import { componentOf } from '@/lib/dashboards/document'
import { useDraftStore, type HeldDraft } from '@/lib/dashboards/draft-store'
import { NO_ROOM_AT_TOP } from '@/lib/dashboards/labels'
import { NEW_DASHBOARD } from '@/lib/dashboards/labels-at-rest'
import {
  ADD_TO_A_DASHBOARD,
  DASHBOARD_NOT_READ,
  KEEP_THE_DRAFT,
  NO_VERSION_SHOWN,
  REPLACE_HELD_LINE,
  REPLACE_IT,
} from '@/lib/dashboards/labels-chat-card'
import { parseDashboardAnswer } from '@/lib/dashboards/parse'
import type { DashboardAnswer, DashboardListItem, PageMessage } from '@/lib/dashboards/types'

import { AddToDashboard, dashboardsToOffer } from '../add-to-dashboard'
import { newClient, wrapperOf } from './card-test-support'

const SHOWN: DashboardListItem = { ...RECORD, shown: true, waiting: false, can_approve: false }
const FIRST_WAITS: DashboardListItem = { ...RECORD, id: 'd-waits', title: 'Waits for approval', shown: false, waiting: true, can_approve: false }
const OTHER_DRAFT: HeldDraft = {
  workspaceId: 'ws-1',
  draft: { title: 'Another draft', described_as: null, document: WORKED_DOCUMENT, dashboard_id: null },
  chatId: 'chat-9',
}

function answer(): DashboardAnswer {
  const read = parseDashboardAnswer(readAnswer())
  if (read === null) throw new Error('the fixture is not of its shape')
  return read
}

function renderPicker() {
  return render(<AddToDashboard card={APP_CARD} chatId="chat-1" />, { wrapper: wrapperOf(newClient()) })
}

async function choose(name: string) {
  fireEvent.keyDown(screen.getByRole('button', { name: ADD_TO_A_DASHBOARD }), { key: 'Enter' })
  const menu = await screen.findByRole('menu')
  fireEvent.click(within(menu).getByRole('menuitem', { name }))
}

function nothingSaved() {
  expect(api.saveDashboardVersion).not.toHaveBeenCalled()
  expect(api.makeDashboard).not.toHaveBeenCalled()
  expect(api.draftDashboard).not.toHaveBeenCalled()
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  router.push.mockReset()
  api.listDashboards.mockResolvedValue([SHOWN, FIRST_WAITS])
  api.getDashboard.mockResolvedValue(answer())
  useDraftStore.getState().clear()
})
afterEach(() => {
  cleanup()
  useDraftStore.getState().clear()
})

describe('the picker', () => {
  it('offers each dashboard with a version shown, then New dashboard', async () => {
    renderPicker()
    fireEvent.keyDown(screen.getByRole('button', { name: ADD_TO_A_DASHBOARD }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    await waitFor(() => expect(within(menu).getAllByRole('menuitem')).toHaveLength(2))
    expect(within(menu).getAllByRole('menuitem').map((item) => item.textContent)).toEqual([RECORD.title, NEW_DASHBOARD])
    expect(dashboardsToOffer([SHOWN, FIRST_WAITS])).toEqual([SHOWN])
    expect(dashboardsToOffer(undefined)).toEqual([])
  })
})

describe('adding to a dashboard', () => {
  it('holds the tile added to its shown version as an unsaved change with this chat and that version, and opens it', async () => {
    renderPicker()
    await choose(RECORD.title)

    await waitFor(() => expect(router.push).toHaveBeenCalledWith(`/dashboards/${DASHBOARD_ID}`))
    expect(api.getDashboard).toHaveBeenCalledWith(DASHBOARD_ID)
    const held = useDraftStore.getState().held
    expect(held).toEqual({
      workspaceId: 'ws-1',
      draft: {
        title: RECORD.title,
        described_as: RECORD.described_as,
        document: addCardTo(answer().document as PageMessage, APP_CARD.document).message,
        dashboard_id: DASHBOARD_ID,
      },
      chatId: 'chat-1',
      baseVersion: SHOWN_VERSION,
    })
    expect(componentOf(held?.draft.document as PageMessage, APP_TILE)).toBeDefined()
    nothingSaved()
  })

  it('adds to the draft already held for that dashboard, keeping its words and its version, without asking', async () => {
    const before: HeldDraft = {
      workspaceId: 'ws-1',
      draft: { title: 'Held title', described_as: 'held words', document: WORKED_DOCUMENT, dashboard_id: DASHBOARD_ID },
      chatId: 'chat-2',
      baseVersion: 'v-1',
    }
    useDraftStore.getState().hold(before)
    renderPicker()
    await choose(RECORD.title)

    await waitFor(() => expect(router.push).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(api.getDashboard).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held?.draft).toEqual({
      ...before.draft,
      document: addCardTo(WORKED_DOCUMENT, APP_CARD.document).message,
    })
    expect(useDraftStore.getState().held?.baseVersion).toBe('v-1')
  })

  it('says why when the tile cannot be added, and holds nothing', async () => {
    const full = { ...WORKED_DOCUMENT, createSurface: { ...WORKED_DOCUMENT.createSurface, components: [
      { id: 'root', component: 'Stack', children: Array.from({ length: 20 }, (_, index) => `text_${index}`) },
      ...Array.from({ length: 20 }, (_, index) => ({ id: `text_${index}`, component: 'Text', text: 'Words' })),
    ] } }
    api.getDashboard.mockResolvedValue({ ...answer(), document: full })
    renderPicker()
    await choose(RECORD.title)

    expect(await screen.findByRole('alert')).toHaveTextContent(NO_ROOM_AT_TOP)
    expect(useDraftStore.getState().held).toBeNull()
    expect(router.push).not.toHaveBeenCalled()
  })

  it('says so for a dashboard with no version shown, and for one that cannot be read', async () => {
    api.getDashboard.mockResolvedValueOnce({ ...answer(), document: null })
    renderPicker()
    await choose(RECORD.title)
    expect(await screen.findByRole('alert')).toHaveTextContent(NO_VERSION_SHOWN)

    api.getDashboard.mockRejectedValueOnce(new Error('network down'))
    await choose(RECORD.title)
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(DASHBOARD_NOT_READ))
    expect(useDraftStore.getState().held).toBeNull()
    expect(router.push).not.toHaveBeenCalled()
  })
})

describe('a new dashboard', () => {
  it('holds the card as a new draft with this chat, and opens the new dashboard', async () => {
    renderPicker()
    await choose(NEW_DASHBOARD)

    expect(useDraftStore.getState().held).toEqual({ workspaceId: 'ws-1', draft: cardAsNewDraft(APP_CARD), chatId: 'chat-1' })
    expect(router.push).toHaveBeenCalledWith('/dashboards/new')
    nothingSaved()
  })
})

describe('a draft waiting elsewhere', () => {
  it('asks first; Keep the draft changes nothing', async () => {
    useDraftStore.getState().hold(OTHER_DRAFT)
    renderPicker()
    await choose(RECORD.title)

    const ask = await screen.findByRole('alertdialog')
    expect(ask).toHaveTextContent(REPLACE_HELD_LINE)
    fireEvent.click(within(ask).getByRole('button', { name: KEEP_THE_DRAFT }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(useDraftStore.getState().held).toEqual(OTHER_DRAFT)
    expect(api.getDashboard).not.toHaveBeenCalled()
    expect(router.push).not.toHaveBeenCalled()
  })

  it('Replace it adds the tile and opens the dashboard', async () => {
    useDraftStore.getState().hold(OTHER_DRAFT)
    renderPicker()
    await choose(RECORD.title)

    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: REPLACE_IT }))

    await waitFor(() => expect(router.push).toHaveBeenCalledWith(`/dashboards/${DASHBOARD_ID}`))
    expect(useDraftStore.getState().held?.draft.dashboard_id).toBe(DASHBOARD_ID)
    expect(useDraftStore.getState().held?.chatId).toBe('chat-1')
  })

  it('asks before a new dashboard replaces it too', async () => {
    useDraftStore.getState().hold({ ...OTHER_DRAFT, draft: { ...OTHER_DRAFT.draft, dashboard_id: DASHBOARD_ID } })
    renderPicker()
    await choose(NEW_DASHBOARD)

    expect(await screen.findByRole('alertdialog')).toBeInTheDocument()
    expect(useDraftStore.getState().held?.draft.dashboard_id).toBe(DASHBOARD_ID)
  })
})
