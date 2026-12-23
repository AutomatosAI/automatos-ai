/**
 * PRD-293 US-403, PRD-315 8.3 — the theme part of Settings → You → Appearance: a person's own choice among the
 * installed themes.
 *
 * - Its card starts closed and says which theme is in use; the page points at the workspace's Appearance.
 * - The rows come from the reads, with their marks: "Private · not reviewed" on unreviewed code, "Needs update" on
 *   a clone whose core page changed, "Update available" with the pending version, "Updates itself; pin to hold" on
 *   an unpinned Marketplace install, "In use" on the person's choice.
 * - The opt-in dialog shows the server's wording and posts the packageId it showed; once the server recorded it,
 *   the choice is stored and the style context reloads into the theme. A 409 refetches and closes.
 * - No manager control is drawn here, for any role; a failed read is the failed card with Retry, never an empty
 *   list; members who may not choose see no choice and the sentence saying who decides; never a Save bar.
 *
 * apiClient is mocked; the step-up path through the real apiClient is in
 * lib/theme-host/__tests__/api-step-up.test.tsx.
 */
import { readFileSync } from 'fs'
import path from 'path'
import type { ReactNode } from 'react'

import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getInstalledThemes: vi.fn(),
  getThemeSettings: vi.fn(),
  getActiveTheme: vi.fn(),
  putThemeChoice: vi.fn(),
  importTheme: vi.fn(),
  optInTheme: vi.fn(),
  setDefaultTheme: vi.fn(),
  compareThemeUpdate: vi.fn(),
  updateThemeInstall: vi.fn(),
  rollbackTheme: vi.fn(),
  uninstallTheme: vi.fn(),
  putThemeSettings: vi.fn(),
  getStudioLook: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({ role: 'owner' }))
const setStyle = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: workspaceState.role } }),
}))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ setStyle }) }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/appearance',
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { OPT_IN_CONFIRM } from '@/components/settings/themes/opt-in-dialog'
import { USE_THEME } from '@/components/settings/themes/installed-row'
import {
  MEMBERS_SEE_ONLY,
  NEEDS_UPDATE,
  PRIVATE_NOT_REVIEWED,
  UPDATES_ITSELF_HINT,
} from '@/components/settings/themes/theme-labels'
import {
  INSTALL_ID,
  OPT_IN_WORDING,
  PACKAGE_ID,
  installRow,
  renderWithQuery,
  themeSettings,
} from '@/components/settings/themes/__tests__/theme-fixtures'
import type { InstalledTheme } from '@/lib/api-client'
import { AppearanceSection } from '../../appearance/appearance-section'
import { TO_WORKSPACE } from '../../appearance/copy'
import { CHOICE_LOCKED } from '../copy'

function serve(installs: InstalledTheme[], choice: string | null = 'studio') {
  api.getInstalledThemes.mockResolvedValue({ installs })
  api.getActiveTheme.mockResolvedValue({ choice, theme: null })
}

async function renderSection(role = 'member') {
  workspaceState.role = role
  renderWithQuery(<AppearanceSection isOperator={false} readOnly={false} />)
  const row = await screen.findByTestId(`installed-theme-${INSTALL_ID}`)
  fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
  return row
}

beforeEach(() => {
  window.localStorage.clear()
  for (const mock of Object.values(api)) mock.mockReset()
  // The page's look part is not what these tests are about: its read never answers, so it stays loading.
  api.getStudioLook.mockReturnValue(new Promise(() => undefined))
  setStyle.mockReset()
  api.getThemeSettings.mockResolvedValue(themeSettings())
  api.putThemeChoice.mockResolvedValue({ choice: INSTALL_ID, theme: null })
  api.optInTheme.mockResolvedValue({ installId: INSTALL_ID, optIn: { required: false, wording: OPT_IN_WORDING, packageId: PACKAGE_ID } })
  serve([installRow()])
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('what every role sees', () => {
  it.each(['owner', 'admin', 'editor', 'viewer', 'member'])('%s: the list and the choice, no manager control, no Save', async (role) => {
    const row = await renderSection(role)

    expect(within(row).getByRole('button', { name: USE_THEME })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Add theme' })).toBeNull()
    expect(screen.queryByTestId('theme-manage-actions')).toBeNull()
    expect(screen.queryByTestId('theme-settings')).toBeNull()
    expect(screen.getByText(MEMBERS_SEE_ONLY)).toBeInTheDocument()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it.each(['admin', 'editor'])('%s: has the way to the workspace page, which everyone may read', async (role) => {
    await renderSection(role)
    expect(screen.getByRole('link', { name: TO_WORKSPACE })).toHaveAttribute('href', '/settings/workspace-appearance')
  })

  it('says so when no theme is installed, never an empty card', async () => {
    serve([])
    workspaceState.role = 'member'
    renderWithQuery(<AppearanceSection isOperator={false} readOnly={false} />)
    expect(await screen.findByTestId('theme-none')).toHaveTextContent('No themes have been added to this workspace yet.')
  })
})

describe('the card (PRD-315 8.3)', () => {
  async function summary() {
    workspaceState.role = 'member'
    renderWithQuery(<AppearanceSection isOperator={false} readOnly={false} />)
    const card = await screen.findByTestId('theme-choice')
    expect(within(card).getAllByRole('button')[0]).toHaveAttribute('aria-expanded', 'false')
    expect(card).toHaveAttribute('id', 'theme')
    return within(card).getByTestId('card-summary').textContent
  }

  it('starts closed and says the theme in use and how many there are', async () => {
    serve([installRow(), installRow({ installId: 'other-1' })])
    expect(await summary()).toBe('Studio in use, 2 themes to choose from')
  })

  it('names an installed theme in use, and says when the workspace set it', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ membersMayChoose: false }))
    serve([installRow()], INSTALL_ID)
    expect(await summary()).toBe('Hello theme in use, set by your workspace')
  })

  it('says when there is nothing to choose from', async () => {
    serve([])
    expect(await summary()).toBe('Studio in use, no themes added')
  })
})

describe('a failed read', () => {
  it('shows the failed card with Retry and no list, and Retry reads again', async () => {
    api.getInstalledThemes.mockRejectedValueOnce(new Error('offline'))
    workspaceState.role = 'member'
    renderWithQuery(<AppearanceSection isOperator={false} readOnly={false} />)

    expect(await screen.findByText('Theme did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('theme-choice')).toBeNull()
    expect(screen.queryByText('No themes have been added to this workspace yet.')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByTestId(`installed-theme-${INSTALL_ID}`)).toBeInTheDocument()
    expect(api.getInstalledThemes).toHaveBeenCalledTimes(2)
  })
})

describe('when members may not choose', () => {
  it('offers no choice and says who decides; the default still reads In use', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ membersMayChoose: false }))
    serve([installRow(), installRow({ installId: 'other-1', themeId: 'acme/other' })], INSTALL_ID)
    const row = await renderSection('member')

    expect(within(row).getByText('In use')).toBeInTheDocument()
    expect(within(screen.getByTestId('installed-theme-other-1')).queryByRole('button', { name: USE_THEME })).toBeNull()
    expect(screen.getByTestId('theme-choice-locked')).toHaveTextContent(CHOICE_LOCKED)
  })
})

describe('labels', () => {
  it('shows "Private · not reviewed" on unreviewed code only', async () => {
    serve([installRow(), installRow({ installId: 'reviewed-1', themeId: 'acme/reviewed', reviewed: true, private: false })])
    const row = await renderSection()

    expect(within(row).getByText(PRIVATE_NOT_REVIEWED)).toBeInTheDocument()
    expect(within(screen.getByTestId('installed-theme-reviewed-1')).queryByText(PRIVATE_NOT_REVIEWED)).toBeNull()
  })

  it('shows "Needs update" for a clone whose core page changed, and not otherwise', async () => {
    serve([installRow({ needsUpdate: true }), installRow({ installId: 'fresh-1', needsUpdate: false })])
    const row = await renderSection()

    expect(within(row).getByTestId('theme-needs-update')).toHaveTextContent(NEEDS_UPDATE)
    expect(within(screen.getByTestId('installed-theme-fresh-1')).queryByTestId('theme-needs-update')).toBeNull()
  })

  it('shows "Update available" with the pending version', async () => {
    serve([installRow({ pendingPackageId: 'next', pendingVersion: '1.1.0' })])
    const row = await renderSection()
    expect(within(row).getByText('Update available · 1.1.0')).toBeInTheDocument()
  })

  it('says "Updates itself; pin to hold" on an unpinned Marketplace install only (publish contract D1)', async () => {
    const listed = { ownerType: 'marketplace', reviewed: true, private: false } as const
    serve([
      installRow(listed),
      installRow({ ...listed, installId: 'pinned-1', themeId: 'acme/pinned', pinnedVersion: '1.0.0' }),
      installRow({ installId: 'upload-1', themeId: 'acme/upload' }),
    ])
    const row = await renderSection()

    const badge = within(row).getByTestId('theme-updates-itself')
    expect(badge).toHaveTextContent('Updates itself; pin to hold')
    expect(badge).toHaveAttribute('title', UPDATES_ITSELF_HINT)
    const pinned = screen.getByTestId('installed-theme-pinned-1')
    expect(within(pinned).queryByTestId('theme-updates-itself')).toBeNull()
    expect(within(pinned).getByText('Pinned to 1.0.0')).toBeInTheDocument()
    expect(within(screen.getByTestId('installed-theme-upload-1')).queryByTestId('theme-updates-itself')).toBeNull()
  })

  it('marks the theme in use and offers no second choice of it', async () => {
    serve([installRow({ optIn: { required: false, wording: OPT_IN_WORDING, packageId: PACKAGE_ID } })], INSTALL_ID)
    const row = await renderSection()

    expect(await within(row).findByText('In use')).toBeInTheDocument()
    expect(within(row).queryByRole('button', { name: USE_THEME })).toBeNull()
  })
})

const OPT_IN_PY = path.resolve(__dirname, '..', '..', '..', '..', '..', '..', 'orchestrator', 'services', 'themes', 'optin.py')

describe('the opt-in and the choice', () => {
  it("the fixture's wording is the server's own (services/themes/optin.py OPT_IN_WORDING)", () => {
    expect(readFileSync(OPT_IN_PY, 'utf8')).toContain(`OPT_IN_WORDING = "${OPT_IN_WORDING}"`)
  })

  it("shows the server's wording, posts the packageId it showed, then stores the choice and reloads into it", async () => {
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: USE_THEME }))

    const dialog = await screen.findByTestId('theme-opt-in-dialog')
    expect(within(dialog).getByTestId('theme-opt-in-wording')).toHaveTextContent(
      'runs with your access to all your workspaces',
    )
    expect(api.putThemeChoice).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: OPT_IN_CONFIRM }))

    await waitFor(() => expect(api.optInTheme).toHaveBeenCalledWith(INSTALL_ID, PACKAGE_ID))
    await waitFor(() => expect(api.putThemeChoice).toHaveBeenCalledWith(INSTALL_ID))
    await waitFor(() => expect(setStyle).toHaveBeenCalledWith(`theme:install:${INSTALL_ID}`))
  })

  it('chooses straight away when this member already opted in to this version', async () => {
    serve([installRow({ optIn: { required: false, wording: OPT_IN_WORDING, packageId: PACKAGE_ID } })])
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: USE_THEME }))

    await waitFor(() => expect(api.putThemeChoice).toHaveBeenCalledWith(INSTALL_ID))
    expect(api.optInTheme).not.toHaveBeenCalled()
    expect(screen.queryByTestId('theme-opt-in-dialog')).toBeNull()
  })

  it('a 409 (the install moved on) chooses nothing, refetches the list and closes the dialog', async () => {
    api.optInTheme.mockRejectedValue(Object.assign(new Error('superseded'), { status: 409, body: { detail: 'superseded' } }))
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: USE_THEME }))
    fireEvent.click(within(await screen.findByTestId('theme-opt-in-dialog')).getByRole('button', { name: OPT_IN_CONFIRM }))

    await waitFor(() => expect(api.getInstalledThemes).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByTestId('theme-opt-in-dialog')).toBeNull())
    expect(api.putThemeChoice).not.toHaveBeenCalled()
    expect(setStyle).not.toHaveBeenCalled()
  })

  it('reopening after a 409 opts in to the refetched version, not the stale one', async () => {
    const NEW_PACKAGE = 'pkg-moved-on'
    api.optInTheme.mockRejectedValueOnce(Object.assign(new Error('superseded'), { status: 409, body: { detail: 'superseded' } }))
    const row = await renderSection()
    api.getInstalledThemes.mockResolvedValue({
      installs: [installRow({ optIn: { required: true, wording: OPT_IN_WORDING, packageId: NEW_PACKAGE } })],
    })
    fireEvent.click(within(row).getByRole('button', { name: USE_THEME }))
    fireEvent.click(within(await screen.findByTestId('theme-opt-in-dialog')).getByRole('button', { name: OPT_IN_CONFIRM }))
    await waitFor(() => expect(screen.queryByTestId('theme-opt-in-dialog')).toBeNull())
    await waitFor(() => expect(api.getInstalledThemes).toHaveBeenCalledTimes(2))

    const fresh = await screen.findByTestId(`installed-theme-${INSTALL_ID}`)
    fireEvent.click(within(fresh).getByRole('button', { name: USE_THEME }))
    fireEvent.click(within(await screen.findByTestId('theme-opt-in-dialog')).getByRole('button', { name: OPT_IN_CONFIRM }))

    await waitFor(() => expect(api.optInTheme).toHaveBeenLastCalledWith(INSTALL_ID, NEW_PACKAGE))
  })

  it('a revoked (disabled) theme cannot be chosen', async () => {
    serve([installRow({ revoked: { level: 'disable', reason: 'Withdrawn by its publisher.' } })])
    const row = await renderSection()

    expect(within(row).getByRole('button', { name: USE_THEME })).toBeDisabled()
    expect(within(row).getByText('Withdrawn by its publisher.')).toBeInTheDocument()
  })
})
