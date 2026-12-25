/**
 * PRD-315 8.2 — ⌘K lists the served menu's pages and the person's own Settings, and a memory opens Memory.
 *
 * - The pages are the menu's: one the person is not served is never listed. Docs opens in a new tab.
 * - Settings' sections and settings come from Settings' own list, for the person who is asking; "theme", "keys" and
 *   "billing" find their section. Choosing one opens its address.
 * - A memory opens Knowledge Base's Memory with the search filled in, and stays listed though its words are not the
 *   query's.
 */
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
const who = vi.hoisted(() => ({ role: 'owner', isAdmin: true }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: nav.push, replace: vi.fn() }) }))
vi.mock('@/components/workspace-provider', () => {
  const context = () => ({ workspace: { id: 'w1', role: who.role }, isLoading: false })
  return { useWorkspaceOptional: context, useWorkspace: context }
})
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: who.isAdmin, isLoading: false }),
  useSystemRoleOptional: () => ({ isAdmin: who.isAdmin, isLoading: false }),
}))
vi.mock('@/lib/settings/overview', () => ({
  getSettingsEdition: async () => ({
    billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false,
  }),
}))
vi.mock('@/lib/theme-host/choice-sync', () => ({
  ThemeChoiceSync: () => null, styleChoices: () => [], useChooseStyle: () => vi.fn(), useWantInstalledThemes: () => undefined,
}))

import { GlobalSearch } from '@/components/shared/global-search'
import { SETTINGS_HASH_EVENT } from '@/components/settings/shell/use-address-hash'
import { apiClient } from '@/lib/api-client'
import { GLOBAL_SEARCH_OPEN_EVENT } from '@/lib/global-search-event'
import { CORE_MENU, menuWithout } from '@/lib/menu/__tests__/menu-fixture'
import { resetMenu, showMenu } from '@/lib/menu/store'

/** A ticket, as the ticket list answers it, and a routine that never was one, as Activity's feed does. */
const TICKETS = [{ id: 1, title: 'Order the beans', status: 'done' }]
const FEED = [{ id: 'routine-4', name: 'Order the milk', status: 'completed' }]
const MEMORY = { id: 'm-1', memory: 'Invoices go out on the first Monday' }

/** Agents answer nothing; the tickets answer TICKETS to "order"; Memory, searched by meaning, answers MEMORY. */
function answer(url: string) {
  if (url.startsWith('/api/v1/tasks?search=order')) return Promise.resolve({ tasks: TICKETS, total: TICKETS.length })
  if (url.startsWith('/api/activity/feed')) return Promise.resolve({ items: FEED })
  return Promise.resolve(url.startsWith('/api/v1/memory/browse') ? { memories: [MEMORY] } : [])
}

async function searchFor(text: string) {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <GlobalSearch />
    </QueryClientProvider>,
  )
  act(() => { window.dispatchEvent(new Event(GLOBAL_SEARCH_OPEN_EVENT)) })
  fireEvent.change(await screen.findByPlaceholderText(/Search pages/), { target: { value: text } })
  return screen.findByRole('dialog')
}

/** The results under a heading, as "<name><where>"; none while the heading is not drawn. */
function listed(dialog: HTMLElement, heading: string): (string | null)[] {
  const group = within(dialog).queryByText(heading, { selector: '[cmdk-group-heading]' })?.closest('[cmdk-group]')
  return group ? within(group as HTMLElement).queryAllByRole('option').map((option) => option.textContent) : []
}

beforeAll(() => {
  // jsdom has no layout: cmdk's list measures itself, and scrolls its active item into view.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => {}
})

beforeEach(() => {
  who.role = 'owner'
  who.isAdmin = true
  vi.spyOn(apiClient, 'request').mockImplementation(((url: string) => answer(url)) as never)
  showMenu(CORE_MENU)
})
afterEach(() => {
  cleanup()
  resetMenu()
  vi.restoreAllMocks()
  nav.push.mockClear()
})

describe('the pages', () => {
  it('finds a page the menu serves, and opens it', async () => {
    const dialog = await searchFor('tools')
    fireEvent.click(await within(dialog).findByText('Tools & Integrations'))
    expect(nav.push).toHaveBeenCalledWith('/tools')
  })

  it('finds a sub-page through the page it is under', async () => {
    const dialog = await searchFor('command board')
    await waitFor(() => expect(listed(dialog, 'Pages')).toEqual(['BoardCommand Center']))
  })

  it('never lists a page the person is not served', async () => {
    act(() => showMenu(menuWithout(CORE_MENU, ['team', 'admin'])))
    const dialog = await searchFor('management')
    await waitFor(() => expect(listed(dialog, 'Pages')).toContain('Agent Management'))
    expect(listed(dialog, 'Pages')).not.toContain('Team Management')
  })

  it('opens Docs in a new tab', async () => {
    const open = vi.spyOn(window, 'open').mockReturnValue(null)
    const dialog = await searchFor('docs')
    fireEvent.click(await within(dialog).findByText('Docs'))
    expect(open).toHaveBeenCalledWith('https://docs.automatos.app', '_blank', 'noopener,noreferrer')
    expect(nav.push).not.toHaveBeenCalled()
  })
})

describe('Settings', () => {
  it.each([
    ['theme', ['AppearanceYou', 'AppearanceWorkspace']],
    ['keys', ['API keysDeveloper', 'ModelsWorkspace']],
    ['billing', ['BillingWorkspace']],
  ])('"%s" finds its section', async (query, sections) => {
    const dialog = await searchFor(query)
    await waitFor(() => expect(listed(dialog, 'Settings')).toEqual(expect.arrayContaining(sections)))
  })

  it('opens the address of what was chosen, and tells a section already open which setting', async () => {
    const heard = vi.fn()
    const listen = (event: Event) => heard((event as CustomEvent<string>).detail)
    window.addEventListener(SETTINGS_HASH_EVENT, listen)
    const dialog = await searchFor('requests a minute')
    const [setting] = await within(dialog).findAllByText('Requests a minute')
    fireEvent.click(setting)
    window.removeEventListener(SETTINGS_HASH_EVENT, listen)
    const hash = '#setting-api_rate_limiting.requests_per_minute'
    expect(nav.push).toHaveBeenCalledWith(`/settings/limits${hash}`)
    expect(heard).toHaveBeenCalledWith(hash)
  })

  it('lists only what the person may open', async () => {
    who.role = 'viewer'
    who.isAdmin = false
    const dialog = await searchFor('appearance')
    await waitFor(() => expect(listed(dialog, 'Settings')).toContain('AppearanceYou'))
    fireEvent.change(screen.getByPlaceholderText(/Search pages/), { target: { value: 'billing' } })
    await waitFor(() => expect(listed(dialog, 'Settings')).toEqual([]))
    fireEvent.change(screen.getByPlaceholderText(/Search pages/), { target: { value: 'limits' } })
    // Everyone may read Limits; the install's own settings in it are only the operator's to find.
    await waitFor(() => expect(listed(dialog, 'Settings')).toEqual(['LimitsWorkspace']))
  })

  it('is not listed before anything is typed', async () => {
    const dialog = await searchFor('')
    await waitFor(() => expect(listed(dialog, 'Pages')).toContain('Tools & Integrations'))
    expect(listed(dialog, 'Settings')).toEqual([])
  })
})

describe('what happened in the workspace', () => {
  it('is under Activity: it holds runs and routines as well as tickets', async () => {
    const dialog = await searchFor('order')
    await within(dialog).findByText('Order the beans', undefined, { timeout: 3000 })
    expect(listed(dialog, 'Activity')).toEqual([expect.stringContaining('Order the beans'), expect.stringContaining('Order the milk')])
  })
})

describe('a page with unsaved changes', () => {
  // As its guard does (shared/page/draft/leave-listeners.ts): stops the click on its way down, and asks.
  const asked = vi.fn()
  const guard = (event: Event) => {
    const link = (event.target as Element).closest('a[href]')
    if (!link) return
    event.preventDefault()
    event.stopPropagation()
    asked(link.getAttribute('href'))
  }
  beforeEach(() => document.addEventListener('click', guard, true))
  afterEach(() => {
    document.removeEventListener('click', guard, true)
    asked.mockClear()
  })

  it('is asked before a page or a setting is opened, and the search goes nowhere itself', async () => {
    const dialog = await searchFor('tools')
    fireEvent.click(await within(dialog).findByText('Tools & Integrations'))
    expect(asked).toHaveBeenCalledWith('/tools')
    cleanup()
    fireEvent.click((await within(await searchFor('requests a minute')).findAllByText('Requests a minute'))[0])
    expect(asked).toHaveBeenLastCalledWith('/settings/limits#setting-api_rate_limiting.requests_per_minute')
    expect(nav.push).not.toHaveBeenCalled()
  })
})

describe('a memory', () => {
  it('stays listed though it was found by its meaning, and opens Memory with the search filled in', async () => {
    const dialog = await searchFor('billing day')
    fireEvent.click(await within(dialog).findByText(MEMORY.memory, undefined, { timeout: 3000 }))
    expect(nav.push).toHaveBeenCalledWith('/documents/memory?q=billing%20day')
  })
})
