/**
 * PRD-315 8.1 — the browser tab says the page's name, then the product's (../page-title.tsx).
 *
 * - The name is the served menu's, and follows it when the menu is loaded or renamed.
 * - A thing with a name of its own (an agent, a Mission, a chat, a room) shows that name once its page has loaded it.
 * - The server's title stays while no name is known, for someone signed out, and where the server gave the page a title
 *   of its own (the 404, a Marketplace item). When Next writes the server's title again, the name is put back.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const at = vi.hoisted(() => ({ pathname: '/tools', params: new URLSearchParams() }))
const ws = vi.hoisted(() => ({ context: { workspace: { id: 'w1' } } as { workspace: { id: string } | null } | null }))
vi.mock('next/navigation', () => ({ usePathname: () => at.pathname, useSearchParams: () => at.params }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ws.context,
  useWorkspace: () => ws.context ?? { workspace: null },
}))

import { PageTitle } from '../page-title'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { missionQueryKeys } from '@/hooks/use-missions-api'
import { roomsQueryKeys } from '@/hooks/use-rooms'
import { EMPTY_CHAT_SESSION } from '@/lib/chat/chat-session'
import { CORE_MENU, menuWithout } from '@/lib/menu/__tests__/menu-fixture'
import { resetMenu, showMenu } from '@/lib/menu/store'
import type { MenuDocument } from '@/lib/menu/types'
import { APP_TITLE } from '@/lib/page-title'
import { useChatSessionStore } from '@/stores/chat-session-store'

const NOT_FOUND = '404: This page could not be found.'

function open(pathname: string, query = '') {
  at.pathname = pathname
  at.params = new URLSearchParams(query)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const page = () => (
    <QueryClientProvider client={client}>
      <PageTitle />
    </QueryClientProvider>
  )
  const { rerender } = render(page())
  const moveTo = (next: string) => {
    at.pathname = next
    at.params = new URLSearchParams()
    rerender(page())
  }
  return { client, moveTo }
}

const tabSays = (title: string) => waitFor(() => expect(document.title).toBe(title))

/** Lets the pending effects, transitions and observers run. */
const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })

const renamed = (id: string, label: string): MenuDocument => ({
  ...CORE_MENU,
  sections: CORE_MENU.sections.map((section) => ({
    ...section,
    entries: section.entries.map((entry) => (entry.id === id ? { ...entry, label } : entry)),
  })),
})

beforeEach(() => {
  document.title = APP_TITLE
  ws.context = { workspace: { id: 'w1' } }
  useChatSessionStore.setState({ session: EMPTY_CHAT_SESSION })
  showMenu(CORE_MENU)
})
afterEach(() => {
  cleanup()
  resetMenu()
})

describe('the page', () => {
  it('goes by its name in the menu, also after moving to another', async () => {
    const { moveTo } = open('/tools')
    await tabSays('Tools & Integrations · Automatos')
    moveTo('/command-center/board')
    await tabSays('Board · Automatos')
  })

  it('goes by its new name once the workspace renames it', async () => {
    open('/tools')
    await tabSays('Tools & Integrations · Automatos')
    act(() => showMenu(renamed('tools', 'Connections')))
    await tabSays('Connections · Automatos')
  })

  it('keeps the title the server sent until the menu is loaded', async () => {
    resetMenu()
    open('/tools')
    await settle()
    expect(document.title).toBe(APP_TITLE)
    act(() => showMenu(CORE_MENU))
    await tabSays('Tools & Integrations · Automatos')
  })
})

describe('a thing with a name of its own', () => {
  it('an agent, once its page has loaded it; before that, the page', async () => {
    const { client } = open('/agents/12/tools')
    await tabSays('Roster · Automatos')
    act(() => { client.setQueryData([...agentQueryKeys.agent('12'), 'icons'], { id: 12, name: 'Scout' }) })
    await tabSays('Scout · Automatos')
    act(() => { client.setQueryData([...agentQueryKeys.agent('12'), 'icons'], { id: 12, name: 'Ranger' }) })
    await tabSays('Ranger · Automatos')
  })

  it('a Mission, by the short title its page is headed with', async () => {
    const { client } = open('/missions/m-1')
    act(() => { client.setQueryData(missionQueryKeys.detail('m-1'), { id: 'm-1', goal: 'Write the launch post. Then share it.', config: null }) })
    await tabSays('Write the launch post · Automatos')
  })

  it('a room', async () => {
    const { client } = open('/rooms', 'room=r-1')
    act(() => { client.setQueryData(roomsQueryKeys.room('r-1'), { id: 'r-1', title: 'Launch week' }) })
    await tabSays('Launch week · Automatos')
  })

  it('a chat, and Chat while it has no name', async () => {
    open('/chat')
    await tabSays('Chat · Automatos')
    act(() => useChatSessionStore.setState({ session: { ...EMPTY_CHAT_SESSION, activeChatId: 'c-1', titles: { 'c-1': 'Plan  the launch' } } }))
    await tabSays('Plan the launch · Automatos')
  })

  it('not the open chat, on another page', async () => {
    useChatSessionStore.setState({ session: { ...EMPTY_CHAT_SESSION, activeChatId: 'c-1', titles: { 'c-1': 'Plan the launch' } } })
    open('/tools')
    await tabSays('Tools & Integrations · Automatos')
  })
})

describe("the server's title", () => {
  it('stays for someone signed out, whatever menu this browser kept', async () => {
    ws.context = { workspace: null }
    open('/tools')
    await settle()
    expect(document.title).toBe(APP_TITLE)
  })

  it('stays where the server gave the page a title of its own', async () => {
    document.title = NOT_FOUND
    open('/tools/nothing-here')
    await settle()
    expect(document.title).toBe(NOT_FOUND)
  })

  it('stays on a page nothing names', async () => {
    showMenu(menuWithout(CORE_MENU, ['tools']))
    open('/tools')
    await settle()
    expect(document.title).toBe(APP_TITLE)
  })

  it('is written again by Next: the name is put back over a shared title, and gives way to a page’s own', async () => {
    open('/marketplace')
    await tabSays('Marketplace · Automatos')
    document.title = 'Automatos Marketplace'
    await tabSays('Marketplace · Automatos')
    document.title = 'Arcade · Automatos Marketplace'
    await settle()
    expect(document.title).toBe('Arcade · Automatos Marketplace')
    document.title = APP_TITLE
    await tabSays('Marketplace · Automatos')
  })
})

describe('where it is mounted', () => {
  it('is mounted once in the providers, inside the query client and the workspace', () => {
    const source = readFileSync(path.resolve(__dirname, '../../providers.tsx'), 'utf8')
    expect(source.match(/<PageTitle \/>/g)).toHaveLength(1)
    expect(source.indexOf('<WorkspaceProvider>')).toBeLessThan(source.indexOf('<PageTitle />'))
    expect(source.indexOf('<PageTitle />')).toBeLessThan(source.indexOf('</WorkspaceProvider>'))
  })
})
