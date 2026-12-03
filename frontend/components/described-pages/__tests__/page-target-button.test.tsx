/**
 * PRD-290 §5.6 (US-203) — a described page's Button that opens a room or a ticket by a field of the record the page
 * shows. The browser reads the button (`{room: {field}}` or `{ticket: {field}}`, exactly one), asks the server what
 * it opens for this viewer and this record (`GET …/pages/{page_id}/opens?record=<id>`), and draws a link only for a
 * button the answer names: one the viewer may not open (not a member of the room) is not drawn at all.
 */
import type { ReactNode } from 'react'
import { screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  getModulePage: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  getModuleRecord: vi.fn(),
}))
const navigation = vi.hoisted(() => ({
  router: { replace: vi.fn(), push: vi.fn() },
  search: new URLSearchParams(''),
}))
const workspace = vi.hoisted(() => ({ value: { workspace: { id: 'ws-1', name: 'Acme', role: 'member' } } }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace.value }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('next/navigation')>()),
  usePathname: () => '/m/automatos/example/incidents',
  useRouter: () => navigation.router,
  useSearchParams: () => navigation.search,
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))

import { parsePageComponent } from '@/lib/described-pages/parse-document'
import type { ComponentOf } from '@/lib/described-pages/types'
import { RECORD_ONE, documentOf } from '@/lib/described-pages/__tests__/page-fixtures'
import { MODULE_ID } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

const ROOM_ID = '7d1c2a4e-5b6f-4a8c-9d0e-1f2a3b4c5d6e'
const TO_ROOM: ComponentOf<'Button'> = { id: 'to-room', component: 'Button', label: 'Open the room', open: { room: { field: 'room' } } }
const TO_TICKET: ComponentOf<'Button'> = { id: 'to-ticket', component: 'Button', label: 'Open the ticket', open: { ticket: { field: 'ticket' } } }

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  navigation.search = new URLSearchParams(`record=${RECORD_ONE}`)
})

describe('a room or ticket button', () => {
  it('opens the room and the ticket the server says this viewer may open', async () => {
    api.get.mockResolvedValue({ opens: { 'to-room': { room: ROOM_ID }, 'to-ticket': { ticket: 42 } } })
    renderDescribed(api, documentOf(TO_ROOM, TO_TICKET), { pageId: 'incident' })

    expect(await screen.findByRole('link', { name: 'Open the room' })).toHaveAttribute('href', `/rooms?room=${ROOM_ID}`)
    expect(screen.getByRole('link', { name: 'Open the ticket' })).toHaveAttribute('href', '/command-center?tab=board&task_id=42')
    expect(api.get).toHaveBeenCalledWith(`/api/modules/${encodeURIComponent(MODULE_ID)}/pages/incident/opens?record=${RECORD_ONE}`)
  })

  it('is not drawn for a viewer the server leaves it out for', async () => {
    api.get.mockResolvedValue({ opens: { 'to-ticket': { ticket: 42 } } })
    renderDescribed(api, documentOf(TO_ROOM, TO_TICKET), { pageId: 'incident' })

    expect(await screen.findByRole('link', { name: 'Open the ticket' })).toBeTruthy()
    expect(screen.queryByRole('link', { name: 'Open the room' })).toBeNull()
    expect(screen.queryByText('Open the room')).toBeNull()
  })

  it('asks nothing and draws nothing while the address names no record', async () => {
    navigation.search = new URLSearchParams('')
    renderDescribed(api, documentOf(TO_ROOM), { pageId: 'incident' })

    await waitFor(() => expect(api.getModulePage).toHaveBeenCalled())
    expect(api.get).not.toHaveBeenCalled()
    expect(screen.queryByText('Open the room')).toBeNull()
  })
})

describe('reading a button that opens a room or a ticket', () => {
  const button = (open: unknown) => parsePageComponent({ id: 'go', component: 'Button', label: 'Go', open })

  it('takes one target naming a field', () => {
    expect(button({ room: { field: 'room' } })).toEqual({ id: 'go', component: 'Button', label: 'Go', open: { room: { field: 'room' } } })
    expect(button({ ticket: { field: 'ticket_ref' } })).not.toBeNull()
  })

  it('refuses two targets, none, an address, or a field off its grammar', () => {
    expect(button({ room: { field: 'room' }, ticket: { field: 'ticket' } })).toBeNull()
    expect(button({})).toBeNull()
    expect(button({ room: { href: '/rooms?room=1' } })).toBeNull()
    expect(button({ room: { field: 'Room Id' } })).toBeNull()
    expect(button({ chat: { field: 'room' } })).toBeNull()
  })
})
