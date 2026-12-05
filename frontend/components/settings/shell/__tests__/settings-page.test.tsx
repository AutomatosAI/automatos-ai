/**
 * PRD-293 US-301, US-302, US-303, US-307 — the Settings page, rendered through its route over stand-ins for the
 * person's facts: `/settings` opens the first section on a wide screen and the list first on a phone; a section has
 * its own address; an old `?tab=` link, an unknown section and a section the person lacks are replaced in place;
 * a section the person may only read is drawn read-only; the search box finds sections.
 *
 * The edition is the hosted one, set here rather than left to the build's default; the enterprise edition's wait
 * for the install's hosted services is use-settings-person.test.tsx's.
 *
 * The section bodies are stand-ins (each tab has its own tests): each draws one button, so the read-only wrapper
 * can be seen to disable it, and one part with an id a hash can name. The install cards are stand-ins too
 * (install-bodies.test.tsx): the operator's draws one button.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  pathname: '/settings',
  search: '',
  role: 'owner' as string,
  isAdmin: false,
  workspaceLoading: false,
  phone: false,
  replace: vi.fn(),
  push: vi.fn(),
  pressed: vi.fn(),
}))

vi.mock('@/lib/edition-name', () => ({ isEnterprise: false, resolveEdition: () => 'saas' }))
vi.mock('@/lib/auth-edition', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/auth-edition')>()),
  authEdition: 'saas',
  isSaaS: true,
  isLocal: false,
  isEnterprise: false,
}))

vi.mock('next/navigation', () => ({
  usePathname: () => world.pathname,
  useSearchParams: () => new URLSearchParams(world.search),
  useRouter: () => ({ replace: world.replace, push: world.push }),
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(() => Promise.reject(new Error('offline'))) } }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="icon" /> }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/hooks/use-below-width', () => ({ useIsBelowWidth: () => world.phone }))
vi.mock('@/hooks/use-cloud-sync', () => ({ useCloudSyncStatus: () => ({ data: undefined, isInitialLoading: false }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: world.workspaceLoading ? null : { id: 'ws-1', role: world.role }, isLoading: world.workspaceLoading }),
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: world.isAdmin, systemRole: world.isAdmin ? 'admin' : 'user', isLoading: false }),
}))
vi.mock('../section-bodies', () => ({
  REBUILT_SECTIONS: new Set<string>(['channels']),
  sectionHeadAction: ({ id }: { id: string }) => (id === 'channels' ? <button type="button">Connect a channel</button> : null),
  SectionBody: ({ id, readOnly }: { id: string; readOnly: boolean }) => (
    <div data-testid={`body-${id}`} data-read-only={readOnly}>
      <button type="button" onPointerDown={world.pressed}>Change it</button>
      <div id={`part-of-${id}`} data-testid={`part-of-${id}`} />
    </div>
  ),
}))
vi.mock('../install-bodies', () => ({
  SectionInstallCard: ({ id, isOperator }: { id: string; isOperator: boolean }) =>
    isOperator && id === 'models' ? <button type="button">Change the whole install</button> : null,
}))

import SettingsPage from '@/app/settings/page'
import SettingsSectionPage from '@/app/settings/[...section]/page'

function at(pathname: string, search = '') {
  world.pathname = pathname
  world.search = search
}

const rows = () => screen.getAllByTestId('settings-section-row')
const rowOf = (section: string) => rows().find((row) => row.getAttribute('data-section') === section)

beforeEach(() => {
  at('/settings')
  world.role = 'owner'
  world.isAdmin = false
  world.workspaceLoading = false
  world.phone = false
  world.replace.mockReset()
  world.push.mockReset()
  world.pressed.mockReset()
  window.history.replaceState(null, '', '/')
})

afterEach(cleanup)

describe('/settings (US-301)', () => {
  it('opens the first section the person has on a wide screen, marked in the list', () => {
    render(<SettingsPage />)

    expect(screen.getByTestId('body-profile')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: 'Profile' })).toBeInTheDocument()
    expect(rowOf('profile')).toHaveAttribute('aria-current', 'page')
    expect(rowOf('profile')).toHaveAttribute('href', '/settings/profile')
    expect(rowOf('auto')).not.toHaveAttribute('aria-current')
    expect(world.replace).not.toHaveBeenCalled()
  })

  it('shows the list first on a phone, with no section open', () => {
    world.phone = true
    render(<SettingsPage />)

    expect(screen.getByTestId('settings-phone-list')).toBeInTheDocument()
    expect(screen.queryByTestId('settings-section')).toBeNull()
    expect(rows().some((row) => row.hasAttribute('aria-current'))).toBe(false)
    expect(screen.getByRole('heading', { level: 1, name: 'Settings' })).toBeInTheDocument()
  })

  it('draws nothing, and replaces nothing, until the person is known', () => {
    world.workspaceLoading = true
    at('/settings/nowhere')
    render(<SettingsSectionPage />)

    expect(screen.getByTestId('settings-loading')).toHaveTextContent('Loading settings…')
    expect(world.replace).not.toHaveBeenCalled()
  })
})

describe('a section at its own address (US-301, US-303)', () => {
  it('opens the section the address names, under its group, with the list beside it', () => {
    at('/settings/channels')
    render(<SettingsSectionPage />)

    const section = screen.getByTestId('settings-section')
    expect(section).toHaveAttribute('data-section', 'channels')
    expect(within(section).getByText('Connections')).toBeInTheDocument()
    expect(screen.getByTestId('body-channels')).toBeInTheDocument()
    expect(rowOf('channels')).toHaveAttribute('aria-current', 'page')
    expect(screen.getByRole('button', { name: 'Switch section: Connections / Channels' })).toBeInTheDocument()
  })

  it('has a way back to the list on a phone', () => {
    world.phone = true
    at('/settings/auto')
    render(<SettingsSectionPage />)

    expect(screen.getByTestId('body-auto')).toBeInTheDocument()
    expect(within(screen.getByTestId('settings-phone-back')).getByRole('link', { name: 'Settings' })).toHaveAttribute('href', '/settings')
  })

  it('lists a hosted owner the groups and sections that are theirs, and no Platform group', () => {
    render(<SettingsPage />)

    const groups = screen.getAllByTestId('settings-group').map((group) => group.getAttribute('data-group'))
    expect(groups).toEqual(['you', 'workspace', 'connections', 'developer'])
    expect(rowOf('billing')).toBeDefined()
    expect(rowOf('prompts')).toBeUndefined()
  })
})

describe('read-only (D29, US-303)', () => {
  it('a viewer sees "View only" on what they may only read, and no section they may not open', () => {
    world.role = 'viewer'
    render(<SettingsPage />)

    expect(within(rowOf('auto') as HTMLElement).getByText('View only')).toBeInTheDocument()
    expect(within(rowOf('profile') as HTMLElement).queryByText('View only')).toBeNull()
    expect(rowOf('credentials')).toBeUndefined()
    expect(rowOf('billing')).toBeUndefined()
  })

  it("a viewer's read-only section says so, and no control in it can be used", () => {
    world.role = 'viewer'
    at('/settings/auto')
    render(<SettingsSectionPage />)

    expect(screen.getByText('You have read-only access.')).toBeInTheDocument()
    expect(screen.getByTestId('settings-read-only')).toBeDisabled()
    expect(within(screen.getByTestId('body-auto')).getByRole('button', { name: 'Change it' })).toBeDisabled()
  })

  it("a manager's section is not wrapped", () => {
    at('/settings/auto')
    render(<SettingsSectionPage />)

    expect(screen.queryByText('You have read-only access.')).toBeNull()
    expect(within(screen.getByTestId('body-auto')).getByRole('button', { name: 'Change it' })).toBeEnabled()
    expect(screen.queryByTestId('settings-section-head-action')).toBeNull()
  })

  it('a rebuilt section is told it is read-only, and is not disabled wholesale', () => {
    world.role = 'viewer'
    at('/settings/channels')
    render(<SettingsSectionPage />)

    expect(screen.getByText('You have read-only access.')).toBeInTheDocument()
    expect(screen.queryByTestId('settings-read-only')).toBeNull()
    expect(screen.getByTestId('body-channels')).toHaveAttribute('data-read-only', 'true')
  })

  it('a press on a control in a read-only section reaches nothing: a menu or a select there cannot open', () => {
    world.role = 'viewer'
    at('/settings/auto')
    const { unmount } = render(<SettingsSectionPage />)
    fireEvent.pointerDown(within(screen.getByTestId('body-auto')).getByRole('button', { name: 'Change it' }))
    expect(world.pressed).not.toHaveBeenCalled()
    unmount()

    world.role = 'owner'
    render(<SettingsSectionPage />)
    fireEvent.pointerDown(within(screen.getByTestId('body-auto')).getByRole('button', { name: 'Change it' }))
    expect(world.pressed).toHaveBeenCalledTimes(1)
  })

  it("an operator who only reads the workspace still changes the install's card, drawn outside the read-only part", () => {
    world.role = 'viewer'
    world.isAdmin = true
    at('/settings/models')
    render(<SettingsSectionPage />)

    const readOnlyPart = screen.getByTestId('settings-read-only')
    const installCard = screen.getByRole('button', { name: 'Change the whole install' })
    expect(within(readOnlyPart).getByRole('button', { name: 'Change it' })).toBeDisabled()
    expect(readOnlyPart).not.toContainElement(installCard)
    expect(installCard).toBeEnabled()
  })

  it('nobody but the operator gets the install card', () => {
    at('/settings/models')
    render(<SettingsSectionPage />)

    expect(screen.queryByRole('button', { name: 'Change the whole install' })).toBeNull()
  })

  it("a section's one action sits at the right of its head", () => {
    at('/settings/channels')
    render(<SettingsSectionPage />)

    const action = screen.getByTestId('settings-section-head-action')
    expect(within(action).getByRole('button', { name: 'Connect a channel' })).toBeInTheDocument()
  })
})

describe('an address with a hash (§4.3)', () => {
  it('scrolls to the part the hash names once the section is drawn', () => {
    const original = Element.prototype.scrollIntoView
    const scrollIntoView = vi.fn()
    Element.prototype.scrollIntoView = scrollIntoView
    window.history.replaceState(null, '', '/settings/models#part-of-models')
    at('/settings/models')
    render(<SettingsSectionPage />)

    expect(scrollIntoView).toHaveBeenCalledTimes(1)
    expect(scrollIntoView.mock.contexts[0]).toBe(screen.getByTestId('part-of-models'))
    Element.prototype.scrollIntoView = original
  })
})

describe('addresses that are replaced (US-302)', () => {
  it('an old ?tab= link goes to its section, its other parameters kept', () => {
    at('/settings', 'tab=billing&checkout=return&plan=pro')
    render(<SettingsPage />)

    expect(world.replace).toHaveBeenCalledWith('/settings/billing?checkout=return&plan=pro')
    expect(screen.queryByTestId('settings-section')).toBeNull()
  })

  it('an old ?tab= link keeps its hash', () => {
    window.history.replaceState(null, '', '/settings?tab=models#model-limit')
    at('/settings', 'tab=models')
    render(<SettingsPage />)

    expect(world.replace).toHaveBeenCalledWith('/settings/models#model-limit')
  })

  it('an unknown section goes to /settings, never the 404', () => {
    at('/settings/nowhere')
    render(<SettingsSectionPage />)

    expect(world.replace).toHaveBeenCalledWith('/settings')
  })

  it('a section the person does not have goes to /settings', () => {
    world.role = 'viewer'
    at('/settings/credentials')
    render(<SettingsSectionPage />)

    expect(world.replace).toHaveBeenCalledWith('/settings')
    expect(screen.queryByTestId('body-credentials')).toBeNull()
  })

  it('a Platform section is the operator’s only', () => {
    at('/settings/limits')
    const { unmount } = render(<SettingsSectionPage />)
    expect(world.replace).toHaveBeenCalledWith('/settings')
    unmount()

    world.replace.mockReset()
    world.isAdmin = true
    render(<SettingsSectionPage />)
    expect(world.replace).not.toHaveBeenCalled()
    expect(screen.getByTestId('body-limits')).toBeInTheDocument()
  })
})

describe('Search settings (US-307)', () => {
  const search = () => screen.getAllByRole('searchbox', { name: 'Search settings' })[0]

  it('finds sections by name under "Sections", and Enter opens the selected one', () => {
    render(<SettingsPage />)

    fireEvent.change(search(), { target: { value: 'mod' } })
    const results = screen.getByTestId('settings-search-results')
    expect(within(results).getByRole('status')).toHaveTextContent('2 sections')
    expect(within(results).getByRole('heading', { name: 'Sections' })).toBeInTheDocument()
    expect(within(results).getAllByTestId('settings-search-result').map((row) => row.getAttribute('href')))
      .toEqual(['/settings/models', '/settings/modules'])

    fireEvent.keyDown(search(), { key: 'ArrowDown' })
    fireEvent.keyDown(search(), { key: 'Enter' })
    expect(world.push).toHaveBeenCalledWith('/settings/modules')
  })

  it('finds only the person’s own sections, and Esc clears the search', () => {
    world.role = 'viewer'
    render(<SettingsPage />)

    fireEvent.change(search(), { target: { value: 'credentials' } })
    expect(screen.getByTestId('settings-search-results')).toHaveTextContent('No match')
    expect(screen.queryAllByTestId('settings-search-result')).toEqual([])

    fireEvent.keyDown(search(), { key: 'Escape' })
    expect(search()).toHaveValue('')
    expect(screen.queryByTestId('settings-search-results')).toBeNull()
  })
})
