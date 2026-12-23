/**
 * PRD-293 US-301, US-302, US-303, US-307, US-208, US-213, US-413 — the Settings page, rendered through its route
 * over stand-ins for the person's facts: `/settings` opens the first section on a wide screen and the list first
 * on a phone; a section has its own address; an old `?tab=` link, an unknown section and a section the person
 * lacks are replaced in place; a section the person may only read is drawn read-only; the search box finds
 * sections and settings, and a result opened with Enter or a click meets the leave question; a section that
 * cannot work carries the server's mark; the sections follow the server's edition read, and a failed read is the
 * failed state with Retry.
 *
 * The edition and the attention marks come from the server's reads (`GET /api/settings/edition`,
 * `GET /api/settings/attention`), answered here through the api client; the edition is the hosted one unless a
 * test says otherwise. The enterprise and local people are use-settings-person.test.tsx's.
 *
 * The section bodies are stand-ins (each section has its own tests): each draws one button, which a reader can
 * still press (the shell disables nothing wholesale; a section draws its own rows read-only), and one part with an
 * id a hash can name; with `world.unsaved` it also holds an unsaved change under its own leave guard, as a
 * section's frame does. The Advanced card is a stand-in too (advanced-card.test.tsx), with its own unsaved draft
 * under `world.advancedUnsaved`; a section draws its own cards "For the whole install" (each section's tests), and which
 * component each section draws is section-bodies.test.tsx's. The link stand-in moves the page with the router on
 * a plain click no one stopped, as Next's Link does.
 */
import { cloneElement } from 'react'
import type { MouseEvent, ReactElement, ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SettingsSectionId } from '@/lib/settings/sections'

const EDITION_PATH = '/api/settings/edition'
const ATTENTION_PATH = '/api/settings/attention'

const world = vi.hoisted(() => ({
  pathname: '/settings',
  search: '',
  role: 'owner' as string,
  isAdmin: false,
  workspaceLoading: false,
  workspaceRefreshing: false,
  workspaceFails: false,
  refreshWorkspace: vi.fn(),
  phone: false,
  unsaved: false,
  advancedUnsaved: false,
  edition: {} as Record<string, unknown>,
  editionFails: false,
  editionHeld: false,
  attention: { sections: [] } as unknown,
  attentionFails: false,
  get: vi.fn(),
  replace: vi.fn(),
  push: vi.fn(),
  pressed: vi.fn(),
}))

const HOSTED_ANSWER = {
  edition: 'saas', sign_in: 'clerk', billing: true, session_mode: false, cloud_sync: false,
  profile_editable: false, multi_person: true, developer: true,
}
const LOCAL_ANSWER = {
  edition: 'local', sign_in: 'none', billing: false, session_mode: true, cloud_sync: false,
  profile_editable: true, multi_person: false, developer: false,
}

vi.mock('next/navigation', () => ({
  usePathname: () => world.pathname,
  useSearchParams: () => new URLSearchParams(world.search),
  useRouter: () => ({ replace: world.replace, push: world.push }),
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  type LinkProps = { href: string; children: ReactNode; onClick?: (event: MouseEvent<HTMLAnchorElement>) => void }
  return {
    default: forwardRef<HTMLAnchorElement, LinkProps>(function Link({ href, children, onClick, ...rest }, ref) {
      const click = (event: MouseEvent<HTMLAnchorElement>) => {
        onClick?.(event)
        if (event.defaultPrevented) return
        event.preventDefault()
        world.push(href)
      }
      return <a ref={ref} href={href} onClick={click} {...rest}>{children}</a>
    }),
  }
})
vi.mock('@/lib/api-client', () => ({ apiClient: { get: world.get } }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="icon" /> }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/hooks/use-below-width', () => ({ useIsBelowWidth: () => world.phone }))
vi.mock('@/hooks/use-cloud-sync', () => ({ useCloudSyncStatus: () => ({ data: undefined, isInitialLoading: false }) }))
vi.mock('@/components/workspace-provider', () => {
  const state = () => {
    const absent = world.workspaceLoading || world.workspaceFails
    return {
      workspace: absent ? null : { id: 'ws-1', role: world.role },
      isLoading: world.workspaceLoading || world.workspaceRefreshing,
      error: world.workspaceFails ? new Error('Failed to fetch workspace') : null,
      refreshWorkspace: world.refreshWorkspace,
    }
  }
  return { useWorkspace: state, useWorkspaceOptional: state }
})
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: world.isAdmin, systemRole: world.isAdmin ? 'admin' : 'user', isLoading: false }),
}))
vi.mock('../section-bodies', async () => {
  const { Unsaved } = await import('./unsaved-stand-in')
  return {
    sectionHeadAction: ({ id }: { id: string }) => (id === 'channels' ? <button type="button">Connect a channel</button> : null),
    SectionBody: ({ id, readOnly }: { id: SettingsSectionId; readOnly: boolean }) => (
      <div data-testid={`body-${id}`} data-read-only={readOnly}>
        <button type="button" onPointerDown={world.pressed}>Change it</button>
        <div id={`part-of-${id}`} data-testid={`part-of-${id}`} />
        {world.unsaved && <Unsaved id={id} label="Stand-in card" testId="stand-in-leave" />}
      </div>
    ),
  }
})
vi.mock('../advanced/advanced-card', async () => {
  const { Unsaved } = await import('./unsaved-stand-in')
  return {
    AdvancedCard: ({ section, isOperator }: { section: SettingsSectionId; isOperator: boolean }) => (
      <>
        {isOperator && <button type="button" data-testid={`advanced-${section}`}>Advanced</button>}
        {world.advancedUnsaved && <Unsaved id={section} label="Advanced" testId="advanced-stand-in-leave" />}
      </>
    ),
  }
})

import { SETTINGS_HASH_EVENT } from '../use-address-hash'
import SettingsPage from '@/app/settings/page'
import SettingsSectionPage from '@/app/settings/[...section]/page'

function at(pathname: string, search = '') {
  world.pathname = pathname
  world.search = search
}

function show(ui: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
    logger: { log: () => {}, warn: () => {}, error: () => {} },
  })
  const view = render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
  /**
   * Draws the same page again, as a change in what it reads does. A fresh element each time: React skips a child
   * handed the very element it already drew, so the page would never read the changed world.
   */
  const again = () => view.rerender(<QueryClientProvider client={client}>{cloneElement(ui)}</QueryClientProvider>)
  return { ...view, again }
}

function answer(path: string): Promise<unknown> {
  if (path === EDITION_PATH) {
    if (world.editionHeld) return new Promise(() => undefined)
    return world.editionFails ? Promise.reject(new Error('offline')) : Promise.resolve(world.edition)
  }
  if (path === ATTENTION_PATH) {
    return world.attentionFails ? Promise.reject(new Error('offline')) : Promise.resolve(world.attention)
  }
  return Promise.reject(new Error('offline'))
}

const rows = () => screen.getAllByTestId('settings-section-row')
const rowOf = (section: string) => rows().find((row) => row.getAttribute('data-section') === section)

beforeEach(() => {
  at('/settings')
  world.role = 'owner'
  world.isAdmin = false
  world.workspaceLoading = false
  world.workspaceRefreshing = false
  world.workspaceFails = false
  world.refreshWorkspace.mockReset()
  world.phone = false
  world.unsaved = false
  world.advancedUnsaved = false
  world.edition = HOSTED_ANSWER
  world.editionFails = false
  world.editionHeld = false
  world.attention = { sections: [] }
  world.attentionFails = false
  world.get.mockReset()
  world.get.mockImplementation(answer)
  world.replace.mockReset()
  world.push.mockReset()
  world.pressed.mockReset()
  window.history.replaceState(null, '', '/')
})

afterEach(cleanup)

describe('/settings (US-301)', () => {
  it('opens the first section the person has on a wide screen, marked in the list', async () => {
    show(<SettingsPage />)

    expect(await screen.findByTestId('body-profile')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Profile' })).toBeInTheDocument()
    expect(rowOf('profile')).toHaveAttribute('aria-current', 'page')
    expect(rowOf('profile')).toHaveAttribute('href', '/settings/profile')
    expect(rowOf('auto')).not.toHaveAttribute('aria-current')
    expect(world.replace).not.toHaveBeenCalled()
  })

  it('shows the list first on a phone, with no section open, scrollable inside fullBleed', async () => {
    world.phone = true
    show(<SettingsPage />)

    const phoneList = await screen.findByTestId('settings-phone-list')
    expect(phoneList).toBeInTheDocument()
    expect(phoneList.className).toContain('flex-1')
    expect(phoneList.className).toContain('min-h-0')
    expect(phoneList.className).toContain('overflow-y-auto')
    expect(screen.queryByTestId('settings-section')).toBeNull()
    expect(rows().some((row) => row.hasAttribute('aria-current'))).toBe(false)
    expect(screen.getByRole('heading', { level: 1, name: 'Settings' })).toBeInTheDocument()
  })

  it('draws nothing, and replaces nothing, until the person is known', () => {
    world.workspaceLoading = true
    at('/settings/nowhere')
    show(<SettingsSectionPage />)

    expect(screen.getByTestId('settings-loading')).toHaveTextContent('Loading settings…')
    expect(world.replace).not.toHaveBeenCalled()
  })
})

describe('the edition, from the server (US-213)', () => {
  it('shows the loading state while the edition is read, and judges no address on a guess', async () => {
    world.editionHeld = true
    at('/settings/billing')
    show(<SettingsSectionPage />)

    await waitFor(() => expect(world.get).toHaveBeenCalledWith(EDITION_PATH))
    expect(screen.getByTestId('settings-loading')).toBeInTheDocument()
    expect(screen.queryAllByTestId('settings-section-row')).toEqual([])
    expect(world.replace).not.toHaveBeenCalled()
  })

  it('shows the failed state with Retry when the edition cannot be read, and Retry reads again', async () => {
    world.editionFails = true
    show(<SettingsPage />)

    const failed = await screen.findByTestId('settings-failed')
    expect(failed).toHaveTextContent('Settings did not load')
    expect(screen.queryAllByTestId('settings-section-row')).toEqual([])
    expect(world.replace).not.toHaveBeenCalled()

    world.editionFails = false
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('body-profile')).toBeInTheDocument()
  })

  it('draws the groups the edition read gives: a local operator has Platform, Session mode and API keys, no Billing', async () => {
    world.edition = LOCAL_ANSWER
    world.isAdmin = true
    show(<SettingsPage />)

    await screen.findByTestId('body-profile')
    expect(screen.getAllByTestId('settings-group').map((group) => group.getAttribute('data-group')))
      .toEqual(['you', 'workspace', 'connections', 'developer', 'platform'])
    expect(rowOf('session-mode')).toBeDefined()
    expect(rowOf('api-keys')).toBeDefined()
    expect(rowOf('webhooks')).toBeUndefined()
    expect(rowOf('billing')).toBeUndefined()
  })
})

describe('a section at its own address (US-301, US-303)', () => {
  it('opens the section the address names, under its group, with the list beside it', async () => {
    at('/settings/channels')
    show(<SettingsSectionPage />)

    const section = await screen.findByTestId('settings-section')
    expect(section).toHaveAttribute('data-section', 'channels')
    expect(within(section).getByText('Connections')).toBeInTheDocument()
    expect(screen.getByTestId('body-channels')).toBeInTheDocument()
    expect(rowOf('channels')).toHaveAttribute('aria-current', 'page')
    expect(screen.getByRole('button', { name: 'Switch section: Connections / Channels' })).toBeInTheDocument()
  })

  it('has a way back to the list on a phone', async () => {
    world.phone = true
    at('/settings/auto')
    show(<SettingsSectionPage />)

    expect(await screen.findByTestId('body-auto')).toBeInTheDocument()
    expect(within(screen.getByTestId('settings-phone-back')).getByRole('link', { name: 'Settings' })).toHaveAttribute('href', '/settings')
  })

  it('lists a hosted owner the groups and sections that are theirs, and no Platform group', async () => {
    show(<SettingsPage />)

    await screen.findByTestId('body-profile')
    const groups = screen.getAllByTestId('settings-group').map((group) => group.getAttribute('data-group'))
    expect(groups).toEqual(['you', 'workspace', 'connections', 'developer'])
    expect(rowOf('billing')).toBeDefined()
    expect(rowOf('prompts')).toBeUndefined()
  })
})

describe('read-only (D29, US-303)', () => {
  it('a viewer sees "View only" on what they may only read, and no section they may not open', async () => {
    world.role = 'viewer'
    show(<SettingsPage />)

    await screen.findByTestId('body-profile')
    expect(within(rowOf('auto') as HTMLElement).getByText('View only')).toBeInTheDocument()
    expect(within(rowOf('profile') as HTMLElement).queryByText('View only')).toBeNull()
    expect(rowOf('credentials')).toBeUndefined()
    expect(rowOf('billing')).toBeUndefined()
  })

  it.each(['auto', 'models', 'channels'])(
    "a viewer's read-only %s says so above its body and tells the body, which draws its own rows read-only",
    async (id) => {
      world.role = 'viewer'
      at(`/settings/${id}`)
      show(<SettingsSectionPage />)

      expect(await screen.findByText('You have read-only access.')).toBeInTheDocument()
      expect(screen.getByTestId(`body-${id}`)).toHaveAttribute('data-read-only', 'true')
      expect(screen.queryByTestId('settings-read-only')).toBeNull()
      const control = within(screen.getByTestId(`body-${id}`)).getByRole('button', { name: 'Change it' })
      expect(control).toBeEnabled()
      fireEvent.pointerDown(control)
      expect(world.pressed).toHaveBeenCalledTimes(1)
    },
  )

  it("a manager's section is not wrapped", async () => {
    at('/settings/auto')
    show(<SettingsSectionPage />)

    await screen.findByTestId('body-auto')
    expect(screen.queryByText('You have read-only access.')).toBeNull()
    expect(within(screen.getByTestId('body-auto')).getByRole('button', { name: 'Change it' })).toBeEnabled()
    expect(screen.queryByTestId('settings-section-head-action')).toBeNull()
  })

  it("a section's one action sits at the right of its head", async () => {
    at('/settings/channels')
    show(<SettingsSectionPage />)

    const action = await screen.findByTestId('settings-section-head-action')
    expect(within(action).getByRole('button', { name: 'Connect a channel' })).toBeInTheDocument()
  })
})

describe('the Advanced card (D30, US-413)', () => {
  it("is drawn under the open section's body for the operator, outside the body a viewer only reads", async () => {
    world.role = 'viewer'
    world.isAdmin = true
    at('/settings/models')
    show(<SettingsSectionPage />)

    const body = await screen.findByTestId('body-models')
    const advanced = screen.getByTestId('advanced-models')
    expect(body).not.toContainElement(advanced)
    expect(advanced).toBeEnabled()
    expect(screen.getByTestId('settings-section')).toContainElement(advanced)
  })

  it('is not drawn for anyone but the operator', async () => {
    at('/settings/models')
    show(<SettingsSectionPage />)

    await screen.findByTestId('body-models')
    expect(screen.queryByTestId('advanced-models')).toBeNull()
  })
})

describe('an address with a hash (§4.3)', () => {
  it('scrolls to the part the hash names once the section is drawn', async () => {
    const original = Element.prototype.scrollIntoView
    const scrollIntoView = vi.fn()
    Element.prototype.scrollIntoView = scrollIntoView
    window.history.replaceState(null, '', '/settings/models#part-of-models')
    at('/settings/models')
    show(<SettingsSectionPage />)

    await screen.findByTestId('part-of-models')
    expect(scrollIntoView).toHaveBeenCalledTimes(1)
    expect(scrollIntoView.mock.contexts[0]).toBe(screen.getByTestId('part-of-models'))
    Element.prototype.scrollIntoView = original
  })
})

describe('addresses that are replaced (US-302)', () => {
  it('an old ?tab= link goes to its section, its other parameters kept', async () => {
    at('/settings', 'tab=billing&checkout=return&plan=pro')
    show(<SettingsPage />)

    await waitFor(() => expect(world.replace).toHaveBeenCalledWith('/settings/billing?checkout=return&plan=pro'))
    expect(screen.queryByTestId('settings-section')).toBeNull()
  })

  it('an old ?tab= link keeps its hash', async () => {
    window.history.replaceState(null, '', '/settings?tab=models#model-limit')
    at('/settings', 'tab=models')
    show(<SettingsPage />)

    await waitFor(() => expect(world.replace).toHaveBeenCalledWith('/settings/models#model-limit'))
  })

  it('an unknown section goes to /settings, never the 404', async () => {
    at('/settings/nowhere')
    show(<SettingsSectionPage />)

    await waitFor(() => expect(world.replace).toHaveBeenCalledWith('/settings'))
  })

  it('a section the person does not have goes to /settings', async () => {
    world.role = 'viewer'
    at('/settings/credentials')
    show(<SettingsSectionPage />)

    await waitFor(() => expect(world.replace).toHaveBeenCalledWith('/settings'))
    expect(screen.queryByTestId('body-credentials')).toBeNull()
  })

  it('a Platform section is the operator’s only', async () => {
    at('/settings/logging')
    const { unmount } = show(<SettingsSectionPage />)
    await waitFor(() => expect(world.replace).toHaveBeenCalledWith('/settings'))
    unmount()

    world.replace.mockReset()
    world.isAdmin = true
    show(<SettingsSectionPage />)
    expect(await screen.findByTestId('body-logging')).toBeInTheDocument()
    expect(world.replace).not.toHaveBeenCalled()
  })

  it('Limits opens for a workspace owner who is not the operator, and read-only for a viewer (PRD-307)', async () => {
    at('/settings/limits')
    const { unmount } = show(<SettingsSectionPage />)
    expect(await screen.findByTestId('body-limits')).toHaveAttribute('data-read-only', 'false')
    unmount()

    world.role = 'viewer'
    show(<SettingsSectionPage />)
    expect(await screen.findByTestId('body-limits')).toHaveAttribute('data-read-only', 'true')
    expect(world.replace).not.toHaveBeenCalled()
  })
})

describe('Search settings (US-307, US-413)', () => {
  const search = () => screen.getAllByRole('searchbox', { name: 'Search settings' })[0]
  const resultOf = (href: string) =>
    screen.getAllByTestId('settings-search-result').find((row) => row.getAttribute('href') === href) as HTMLElement

  it('finds sections by name under "Sections", and Enter opens the selected one', async () => {
    show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    fireEvent.change(search(), { target: { value: 'mod' } })
    const results = screen.getByTestId('settings-search-results')
    expect(within(results).getByRole('status')).toHaveTextContent(/^2 sections, \d+ settings$/)
    expect(within(results).getByRole('heading', { name: 'Sections' })).toBeInTheDocument()
    expect(within(results).getAllByTestId('settings-search-result').slice(0, 2).map((row) => row.getAttribute('href')))
      .toEqual(['/settings/models', '/settings/modules'])

    fireEvent.keyDown(search(), { key: 'ArrowDown' })
    fireEvent.keyDown(search(), { key: 'Enter' })
    expect(world.push).toHaveBeenCalledWith('/settings/modules')
  })

  it('finds a setting by its label under "Settings", where it lives, with the address of its row', async () => {
    world.isAdmin = true
    world.edition = LOCAL_ANSWER
    show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    fireEvent.change(search(), { target: { value: 'requests a minute' } })
    const results = screen.getByTestId('settings-search-results')
    expect(within(results).getByRole('heading', { name: 'Settings' })).toBeInTheDocument()
    const found = resultOf('/settings/limits#setting-api_rate_limiting.requests_per_minute')
    expect(found).toHaveTextContent('Requests a minute')
    expect(found).toHaveTextContent('Limits · Workspace')
  })

  it('finds only the person’s own sections, and Esc clears the search', async () => {
    world.role = 'viewer'
    show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    fireEvent.change(search(), { target: { value: 'credentials' } })
    expect(screen.getByTestId('settings-search-results')).toHaveTextContent('No match')
    expect(screen.queryAllByTestId('settings-search-result')).toEqual([])

    fireEvent.keyDown(search(), { key: 'Escape' })
    expect(search()).toHaveValue('')
    expect(screen.queryByTestId('settings-search-results')).toBeNull()
  })

  it('never finds a setting of a section the person does not have', async () => {
    show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    // Only the operator has the setting whose label has "daily": it is the install's, in Limits.
    fireEvent.change(search(), { target: { value: 'daily' } })
    expect(screen.getByTestId('settings-search-results')).toHaveTextContent('No match')
  })
})

describe('a search result and the leave question (§4.8, Leave-box)', () => {
  const search = () => screen.getAllByRole('searchbox', { name: 'Search settings' })[0]

  async function openWithUnsavedChange() {
    world.unsaved = true
    at('/settings/auto')
    show(<SettingsSectionPage />)
    await screen.findByTestId('body-auto')
    fireEvent.change(search(), { target: { value: 'mod' } })
  }

  it('Enter on a result asks first, and goes nowhere past the question', async () => {
    await openWithUnsavedChange()
    fireEvent.keyDown(search(), { key: 'Enter' })

    expect(await screen.findByTestId('stand-in-leave')).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })

  it('a click on a result asks the same question, and goes nowhere past it', async () => {
    await openWithUnsavedChange()
    fireEvent.click(screen.getAllByTestId('settings-search-result')[0])

    expect(await screen.findByTestId('stand-in-leave')).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })

  it('Stay keeps the person on the section', async () => {
    await openWithUnsavedChange()
    fireEvent.keyDown(search(), { key: 'Enter' })
    fireEvent.click(within(await screen.findByTestId('stand-in-leave')).getByRole('button', { name: 'Stay' }))

    await waitFor(() => expect(screen.queryByTestId('stand-in-leave')).toBeNull())
    expect(world.push).not.toHaveBeenCalled()
    expect(screen.getByTestId('body-auto')).toBeInTheDocument()
  })
})

describe('attention marks (US-208)', () => {
  const DETAIL = 'Auto’s model has no key to run with.'
  const NO_KEY = { section: 'models', word: 'No key', detail: DETAIL }

  it("marks a section that cannot work with the server's word, its sentence for a pointer and a screen reader", async () => {
    world.attention = { sections: [NO_KEY, { section: 'prompts', word: 'Not set up', detail: 'x' }] }
    show(<SettingsPage />)
    await screen.findAllByTestId('settings-section-row')

    const mark = await within(rowOf('models') as HTMLElement).findByTestId('settings-attention')
    expect(mark).toHaveTextContent('No key')
    expect(mark).toHaveAttribute('title', DETAIL)
    expect(rowOf('models')).toHaveAccessibleDescription(DETAIL)
    expect(within(rowOf('auto') as HTMLElement).queryByTestId('settings-attention')).toBeNull()
    expect(screen.getAllByTestId('settings-attention')).toHaveLength(1)
  })

  it("draws the mark in the phone's list", async () => {
    world.phone = true
    world.attention = { sections: [NO_KEY] }
    show(<SettingsPage />)

    const list = await screen.findByTestId('settings-phone-list')
    expect(await within(list).findByText('No key')).toBeInTheDocument()
  })

  it("draws the mark in the switcher's panel", async () => {
    vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
    world.attention = { sections: [NO_KEY] }
    at('/settings/auto')
    show(<SettingsSectionPage />)
    await screen.findAllByTestId('settings-section-row')
    await within(rowOf('models') as HTMLElement).findByTestId('settings-attention')

    fireEvent.click(screen.getByRole('button', { name: 'Switch section: Workspace / Auto' }))
    await waitFor(() => expect(screen.getAllByText('No key')).toHaveLength(2))
  })

  it('a failed read shows no marks and breaks nothing', async () => {
    world.attentionFails = true
    show(<SettingsPage />)

    expect(await screen.findByTestId('body-profile')).toBeInTheDocument()
    await waitFor(() => expect(world.get).toHaveBeenCalledWith(ATTENTION_PATH))
    expect(screen.queryAllByTestId('settings-attention')).toEqual([])
    expect(rows().length).toBeGreaterThan(0)
  })
})

describe('one leave question for the whole page (§4.5)', () => {
  it("names the body's and the Advanced card's unsaved changes in one question, asked once", async () => {
    world.isAdmin = true
    world.unsaved = true
    world.advancedUnsaved = true
    at('/settings/models')
    show(<SettingsSectionPage />)
    await screen.findByTestId('body-models')

    fireEvent.click(rowOf('auto') as HTMLElement)
    expect(await screen.findByTestId('stand-in-leave')).toBeInTheDocument()
    expect(screen.queryByTestId('advanced-stand-in-leave')).toBeNull()
    expect(screen.getByText('Stand-in has unsaved changes on Stand-in card and Advanced. Save them before you leave?')).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })

  it('asks for an unsaved Advanced card alone, under its own test id', async () => {
    world.isAdmin = true
    world.advancedUnsaved = true
    at('/settings/models')
    show(<SettingsSectionPage />)
    await screen.findByTestId('body-models')

    fireEvent.click(rowOf('auto') as HTMLElement)
    expect(await screen.findByTestId('advanced-stand-in-leave')).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })
})

describe('a section drawn at /settings (§4.5)', () => {
  it('asks before the highlighted row opens the section at its own address, another route', async () => {
    world.unsaved = true
    show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    fireEvent.click(rowOf('profile') as HTMLElement)
    expect(await screen.findByTestId('stand-in-leave')).toBeInTheDocument()
    expect(world.push).not.toHaveBeenCalled()
  })

  it('stays drawn, with what is unsaved, when the window narrows to a phone', async () => {
    world.unsaved = true
    const view = show(<SettingsPage />)
    await screen.findByTestId('body-profile')

    world.phone = true
    view.again()
    expect(screen.getByTestId('body-profile')).toBeInTheDocument()
    expect(screen.queryByTestId('settings-phone-list')).toBeNull()
    expect(screen.queryByTestId('settings-phone-back')).toBeNull()
  })
})

describe('reading the workspace again (§4.5)', () => {
  it('keeps the page drawn while a save reads the workspace again: the loading state is for the first read only', async () => {
    world.unsaved = true
    at('/settings/auto')
    const view = show(<SettingsSectionPage />)
    const body = await screen.findByTestId('body-auto')

    world.workspaceRefreshing = true
    view.again()
    expect(screen.queryByTestId('settings-loading')).toBeNull()
    expect(screen.getByTestId('body-auto')).toBe(body)
  })

  it('says the workspace could not be read, in plain words, and Retry reads it again', async () => {
    world.workspaceFails = true
    show(<SettingsPage />)

    const failed = await screen.findByTestId('settings-failed')
    expect(failed).toHaveTextContent('Settings did not load')
    expect(failed).toHaveTextContent('Your workspace could not be read, so Settings cannot tell which sections are yours.')
    expect(screen.queryByTestId('settings-loading')).toBeNull()
    expect(world.get).not.toHaveBeenCalledWith(EDITION_PATH)

    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(world.refreshWorkspace).toHaveBeenCalledTimes(1)
  })
})

describe('a search result on the open section (§4.8, US-413)', () => {
  it('tells the open section the hash it names, so a folded card can open on it', async () => {
    world.isAdmin = true
    world.edition = LOCAL_ANSWER
    at('/settings/limits')
    show(<SettingsSectionPage />)
    await screen.findByTestId('body-limits')
    const heard = vi.fn()
    const listen = (event: Event) => heard((event as CustomEvent<string>).detail)
    window.addEventListener(SETTINGS_HASH_EVENT, listen)

    fireEvent.change(screen.getAllByRole('searchbox', { name: 'Search settings' })[0], { target: { value: 'requests a minute' } })
    const href = '/settings/limits#setting-api_rate_limiting.requests_per_minute'
    const found = screen.getAllByTestId('settings-search-result').find((row) => row.getAttribute('href') === href) as HTMLElement
    fireEvent.click(found)
    window.removeEventListener(SETTINGS_HASH_EVENT, listen)

    expect(heard).toHaveBeenCalledWith('#setting-api_rate_limiting.requests_per_minute')
    expect(world.push).toHaveBeenCalledWith(href)
  })
})
