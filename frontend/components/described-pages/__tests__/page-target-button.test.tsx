/**
 * PRD-290 §5.6 (US-203): a described page's Button that opens a room or a ticket by a field of the record the page
 * shows. Since PRD-300 Wave 2 (US-221) the button's action is A2UI's event, `open_room` or `open_ticket`, its context
 * naming the field. The browser asks the server what each button opens for this viewer and this record
 * (`GET …/pages/{page_id}/opens?record=<id>`, keyed by the button's id), and draws a link only for a button the
 * answer names: one the viewer may not open (not a member of the room) is not drawn at all. Pressing it raises the
 * event, and the page's host goes where the server's answer says.
 */
import type { MouseEventHandler, ReactNode } from 'react'
import { fireEvent, screen, waitFor } from '@testing-library/react'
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
  default: ({ href, children, onClick }: { href: string; children: ReactNode; onClick?: MouseEventHandler<HTMLAnchorElement> }) => (
    <a href={href} onClick={onClick}>{children}</a>
  ),
}))
vi.mock('next/dynamic', async () => {
  const live = await import('../live-module-surface')
  return { default: () => live.LiveModuleSurface }
})
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))

import { recordPartOf } from '@/lib/described-pages/record-parts'
import type { ComponentOf } from '@/lib/described-pages/types'
import { RECORD_ONE, documentOf } from '@/lib/described-pages/__tests__/page-fixtures'
import { MODULE_ID } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

const ROOM_ID = '7d1c2a4e-5b6f-4a8c-9d0e-1f2a3b4c5d6e'
const TO_ROOM: ComponentOf<'Button'> = {
  id: 'to_room',
  component: 'Button',
  label: 'Open the room',
  action: { event: { name: 'open_room', context: { field: 'room' } } },
}
const TO_TICKET: ComponentOf<'Button'> = {
  id: 'to_ticket',
  component: 'Button',
  label: 'Open the ticket',
  action: { event: { name: 'open_ticket', context: { field: 'ticket' } } },
}

beforeEach(() => {
  for (const mock of [...Object.values(api), ...Object.values(navigation.router)]) mock.mockReset()
  navigation.search = new URLSearchParams(`record=${RECORD_ONE}`)
})

describe('a room or ticket button', () => {
  it('opens the room and the ticket the server says this viewer may open', async () => {
    api.get.mockResolvedValue({ opens: { to_room: { room: ROOM_ID }, to_ticket: { ticket: 42 } } })
    renderDescribed(api, documentOf(TO_ROOM, TO_TICKET), { pageId: 'incident' })

    expect(await screen.findByRole('link', { name: 'Open the room' })).toHaveAttribute('href', `/rooms?room=${ROOM_ID}`)
    expect(screen.getByRole('link', { name: 'Open the ticket' })).toHaveAttribute('href', '/command-center/board?task_id=42')
    expect(api.get).toHaveBeenCalledWith(`/api/modules/${encodeURIComponent(MODULE_ID)}/pages/incident/opens?record=${RECORD_ONE}`)
  })

  it('goes where the server says when the button is pressed', async () => {
    api.get.mockResolvedValue({ opens: { to_room: { room: ROOM_ID }, to_ticket: { ticket: 42 } } })
    renderDescribed(api, documentOf(TO_ROOM, TO_TICKET), { pageId: 'incident' })

    fireEvent.click(await screen.findByRole('link', { name: 'Open the ticket' }))
    await waitFor(() => expect(navigation.router.push).toHaveBeenCalledWith('/command-center/board?task_id=42'))
    fireEvent.click(screen.getByRole('link', { name: 'Open the room' }))
    await waitFor(() => expect(navigation.router.push).toHaveBeenLastCalledWith(`/rooms?room=${ROOM_ID}`))
  })

  it('is not drawn for a viewer the server leaves it out for', async () => {
    api.get.mockResolvedValue({ opens: { to_ticket: { ticket: 42 } } })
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
  const button = (action: unknown) => recordPartOf({ id: 'go', component: 'Button', label: 'Go', action })
  const event = (name: string, context: unknown) => ({ event: { name, context } })

  it('takes one event naming a field', () => {
    expect(button(event('open_room', { field: 'room' }))).toEqual({
      id: 'go',
      component: 'Button',
      label: 'Go',
      action: { event: { name: 'open_room', context: { field: 'room' } } },
    })
    expect(button(event('open_ticket', { field: 'ticket_ref' }))).not.toBeNull()
  })

  it('refuses two names, none, an address, a field off its grammar, or another event', () => {
    expect(button(event('open_room', { field: 'room', page: 'incident' }))).toBeNull()
    expect(button(event('open_room', {}))).toBeNull()
    expect(button(event('open_room', { href: '/rooms?room=1' }))).toBeNull()
    expect(button(event('open_room', { field: 'Room Id' }))).toBeNull()
    expect(button(event('open_chat', { field: 'room' }))).toBeNull()
    expect(button({ room: { field: 'room' } })).toBeNull()
  })
})
