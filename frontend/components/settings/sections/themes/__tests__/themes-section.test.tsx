/**
 * PRD-293 US-406, PRD-315 8.3 — the themes part of Settings → Workspace → Appearance: Install theme with the scan
 * report, update (compare and apply), rollback, uninstall, the workspace default and the workspace's theme settings,
 * as a manager sees them; the read-only view of an editor or viewer (D29); an admin whom "who may install" leaves
 * out (§4.10); a failed read; the cards that open and close (PRD-315 1.15).
 *
 * `@clerk/nextjs` is a double that does what Clerk's `createReverificationHandler` does
 * (`@clerk/shared` react/index.mjs:1529-1576) when the caller passes no `onNeedsReverification`:
 * call the fetcher; on Clerk's own `isReverificationHint(result)`, open Clerk's reverification
 * (here `openReverification`, which completes), and call the fetcher ONE more time. So a step-up
 * 403 from the upload or a settings change is proved to reach Clerk from the section.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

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
const clerk = vi.hoisted(() => ({ openReverification: vi.fn() }))
const workspaceState = vi.hoisted(() => ({ role: 'owner' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: workspaceState.role } }),
}))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ setStyle: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/workspace-appearance',
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('@clerk/nextjs', async () => {
  const { isReverificationHint } = await import('@clerk/shared/authorization-errors')
  type Fetcher = (...args: unknown[]) => Promise<unknown>
  return {
    useReverification: (fetcher: Fetcher) => async (...args: unknown[]) => {
      let result = await fetcher(...args)
      if (isReverificationHint(result)) {
        await clerk.openReverification()
        result = await fetcher(...args)
      }
      return result
    },
  }
})

import { toast } from 'sonner'

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { APPLY_UPDATE } from '@/components/settings/themes/update-compare'
import { INSTALL_THEME, UPLOADS_OFF } from '@/components/settings/themes/install-theme'
import { MEMBERS_SEE_ONLY, PRIVATE_NOT_REVIEWED, UNREVIEWED_NOT_DEFAULT } from '@/components/settings/themes/theme-labels'
import {
  INSTALL_ID,
  NEXT_PACKAGE_ID,
  PACKAGE_ID,
  installRow,
  renderWithQuery,
  stepUpError,
  themeSettings,
} from '@/components/settings/themes/__tests__/theme-fixtures'
import { WorkspaceAppearanceSection } from '../../appearance/workspace-appearance-section'
import { OWNER_ONLY_ROLE, PLATFORM_OFF_LOCK } from '../copy'

const SCAN_REPORT = {
  schema: 'automatos-theme-scan/v1',
  verdict: 'not_run',
  checks: {
    sizes: { status: 'pass', packageBytes: 20480, codeBytes: 10240, entryBytes: 2048 },
    cssScope: { status: 'pass', path: 'dist/theme.css' },
    looks: { status: 'pass', presets: ['default'] },
    contrast: { status: 'not_run', reason: 'Not measured: no colour pairs.', presets: [{ id: 'default', status: 'not_run' }] },
    automated: { status: 'not_run', reason: 'The automated review stage did not run.' },
  },
}

const UPLOAD = {
  package: {
    id: PACKAGE_ID, themeId: 'acme/hello', version: '1.0.0', name: 'Hello theme', digest: 'a'.repeat(64),
    ownerType: 'workspace', reviewed: false, scanVerdict: 'not_run', scanReport: SCAN_REPORT,
  },
  install: { id: INSTALL_ID, themeId: 'acme/hello', packageId: PACKAGE_ID, pendingPackageId: null, isDefault: false },
  status: 'installed',
  duplicate: false,
}

const COMPARISON = {
  installId: INSTALL_ID,
  from: { packageId: PACKAGE_ID, version: '1.0.0', reviewed: false },
  to: { packageId: NEXT_PACKAGE_ID, version: '1.1.0', reviewed: false },
  files: { added: ['dist/extra.js'], removed: [], changed: ['dist/entry.js'] },
  scan: { verdict: { from: 'not_run', to: 'not_run' }, changed: { checks: { from: 1, to: 2 } } },
}

const PIN = { installId: INSTALL_ID, themeId: 'acme/hello', version: '1.0.0', pinnedVersion: null, pinnableVersions: ['1.0.0'] }

function chooseFile(): File {
  const file = new File(['zip'], 'hello.autotheme', { type: 'application/zip' })
  fireEvent.change(screen.getByTestId('install-theme-input'), { target: { files: [file] } })
  return file
}

/** The section once it has read, as it starts: every card of the main column closed. */
async function renderClosed(role = 'owner', readOnly = false) {
  workspaceState.role = role
  const view = renderWithQuery(<WorkspaceAppearanceSection isOperator={false} readOnly={readOnly} />)
  await screen.findByTestId(`installed-theme-${INSTALL_ID}`)
  return view
}

/** The same with its cards opened, and the theme's row. */
async function renderSection(role = 'owner', readOnly = false) {
  await renderClosed(role, readOnly)
  fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
  return screen.getByTestId(`installed-theme-${INSTALL_ID}`)
}

beforeEach(() => {
  window.localStorage.clear()
  for (const mock of Object.values(api)) mock.mockReset()
  // The page's look part is not what these tests are about: its read never answers, so it stays loading.
  api.getStudioLook.mockReturnValue(new Promise(() => undefined))
  clerk.openReverification.mockReset()
  clerk.openReverification.mockResolvedValue(undefined)
  api.getInstalledThemes.mockResolvedValue({ installs: [installRow()] })
  api.getActiveTheme.mockResolvedValue({ choice: 'studio', theme: null })
  api.getThemeSettings.mockResolvedValue(themeSettings())
})

describe('who sees what', () => {
  it.each(['owner', 'admin'])('%s: Install theme, the manage actions and the theme settings; never a Save bar', async (role) => {
    const row = await renderSection(role)

    expect(screen.getByRole('button', { name: INSTALL_THEME })).toBeInTheDocument()
    expect(within(row).getByTestId('theme-manage-actions')).toBeInTheDocument()
    expect(within(row).getByRole('button', { name: 'Remove' })).toBeInTheDocument()
    expect(screen.getByRole('switch', { name: 'Members choose their own theme' })).toBeInTheDocument()
    expect(screen.queryByText(MEMBERS_SEE_ONLY)).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it.each(['editor', 'viewer'])('%s reads the list and every value as words, with no control', async (role) => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ pins: [PIN] }))
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow({ pendingPackageId: NEXT_PACKAGE_ID, previousPackageId: 'p-0' })] })
    const row = await renderSection(role, true)

    expect(within(row).getByText(PRIVATE_NOT_REVIEWED)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: INSTALL_THEME })).toBeNull()
    expect(screen.queryByTestId('theme-manage-actions')).toBeNull()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.queryByRole('combobox')).toBeNull()
    expect(screen.getByTestId('theme-members-may-choose')).toHaveTextContent('On')
    expect(screen.getByTestId('theme-install-role')).toHaveTextContent('Owners and admins')
    expect(screen.getByTestId(`theme-pin-${INSTALL_ID}`)).toHaveTextContent('Not pinned')
    expect(screen.getByText(MEMBERS_SEE_ONLY)).toBeInTheDocument()
  })

  it('a failed read shows the failed card with Retry and no list, and Retry reads again', async () => {
    api.getThemeSettings.mockRejectedValueOnce(new Error('offline'))
    workspaceState.role = 'owner'
    renderWithQuery(<WorkspaceAppearanceSection isOperator={false} readOnly={false} />)

    expect(await screen.findByText('Themes did not load')).toBeInTheDocument()
    expect(screen.queryByTestId('themes-installed')).toBeNull()
    expect(screen.queryByRole('button', { name: INSTALL_THEME })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByTestId(`installed-theme-${INSTALL_ID}`)).toBeInTheDocument()
    expect(api.getThemeSettings).toHaveBeenCalledTimes(2)
  })

  it('an unreviewed theme cannot be made the workspace default, and the row says why', async () => {
    const row = await renderSection()
    expect(within(row).getByRole('button', { name: 'Make default' })).toBeDisabled()
    expect(within(row).getByText(UNREVIEWED_NOT_DEFAULT)).toBeVisible()
  })
})

describe('the cards of the main column open and close (PRD-315 1.15)', () => {
  const CARDS = ['themes-installed', 'theme-settings', 'theme-pins']
  const summaryOf = (card: string) => within(screen.getByTestId(card)).getByTestId('card-summary').textContent
  const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
  const openStates = () => CARDS.map((card) => header(card).getAttribute('aria-expanded'))

  const WITHDRAWN = { level: 'warn' as const, reason: 'Withdrawn by its author.' }
  const THREE = [installRow({ pendingPackageId: NEXT_PACKAGE_ID }), installRow({ installId: 'i-2' }), installRow({ installId: 'i-3' })]
  const holds = (...withdrawn: string[]) => api.getInstalledThemes.mockResolvedValue({
    installs: THREE.map((row) => (withdrawn.includes(row.installId) ? { ...row, revoked: WITHDRAWN } : row)),
  })

  beforeEach(() => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ pins: [PIN, { ...PIN, installId: 'i-2', pinnedVersion: '1.0.0' }] }))
    holds()
  })

  it('start closed, each saying its values in one line', async () => {
    await renderClosed()
    expect(openStates()).toEqual(['false', 'false', 'false'])
    expect(CARDS.map(summaryOf)).toEqual(['3 themes, 1 update', 'Members may choose, admins add themes', '1 pinned'])
    expect(header('themes-install')).toHaveAttribute('aria-expanded', 'false')
    expect(summaryOf('themes-install')).toBe('Upload a .autotheme file')
  })

  it('Install a theme says while it is closed why nobody may upload (PRD-315 8.3)', async () => {
    api.getThemeSettings.mockResolvedValue(
      themeSettings({ privateUploads: { setting: 'off', source: 'workspace', default: 'on', platform: 'auto', effective: 'off' } }),
    )
    await renderClosed()
    expect(summaryOf('themes-install')).toBe(UPLOADS_OFF)
  })

  it('say the other values too', async () => {
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow()] })
    api.getThemeSettings.mockResolvedValue(themeSettings({ membersMayChoose: false, installRole: 'owner', pins: [PIN] }))
    await renderClosed()
    expect(CARDS.map(summaryOf)).toEqual(['1 theme', 'Members see the workspace default, only the owner adds themes', 'None pinned'])
  })

  it('come back as they were left (PRD-315 1.10)', async () => {
    const { unmount } = await renderClosed()
    fireEvent.click(header('theme-settings'))
    unmount()
    await renderClosed()
    expect(openStates()).toEqual(['false', 'true', 'false'])
  })

  it('open on a theme that was withdrawn, once for each: closed, it says so and stays closed', async () => {
    holds('i-3')
    const first = await renderClosed()
    expect(openStates()).toEqual(['true', 'false', 'false'])
    fireEvent.click(header('themes-installed'))
    expect(summaryOf('themes-installed')).toBe('3 themes, 1 update, 1 with a warning')
    first.unmount()

    const second = await renderClosed()
    expect(openStates()).toEqual(['false', 'false', 'false'])
    second.unmount()

    holds('i-2', 'i-3')
    await renderClosed()
    expect(openStates()).toEqual(['true', 'false', 'false'])
  })
})

describe('an admin when only the owner may install (§4.10)', () => {
  beforeEach(() => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ canInstall: false, installRole: 'owner', pins: [PIN] }))
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow({ pendingPackageId: NEXT_PACKAGE_ID, previousPackageId: 'p-0' })] })
  })

  it('draws no Review update or Roll back, says who does, and keeps Uninstall and the default', async () => {
    const row = await renderSection('admin')

    expect(within(row).queryByRole('button', { name: 'Review update' })).toBeNull()
    expect(within(row).queryByRole('button', { name: 'Roll back' })).toBeNull()
    expect(within(row).getByRole('button', { name: 'Remove' })).toBeEnabled()
    expect(screen.getByTestId('themes-install-locked')).toHaveTextContent('only the workspace owner adds, updates, rolls back and pins')
    expect(screen.getByRole('button', { name: INSTALL_THEME })).toBeDisabled()
  })

  it('locks the pins and who may install, with the reason', async () => {
    await renderSection('admin')

    expect(screen.getByLabelText('Hello theme')).toBeDisabled()
    expect(screen.getByLabelText('Who may add themes')).toBeDisabled()
    expect(within(screen.getByTestId('theme-install-role')).getByTestId('setting-row-locked')).toHaveTextContent(OWNER_ONLY_ROLE)
  })
})

describe('Install theme', () => {
  it('uploads the package and shows the scan report with "Private · not reviewed"', async () => {
    api.importTheme.mockResolvedValue(UPLOAD)
    await renderSection()
    const file = chooseFile()

    await waitFor(() => expect(api.importTheme).toHaveBeenCalledWith(file))
    const result = await screen.findByTestId('theme-upload-result')
    expect(within(result).getByText(PRIVATE_NOT_REVIEWED)).toBeInTheDocument()
    const report = within(result).getByTestId('theme-scan-report')
    expect(within(report).getByText('Sizes')).toBeInTheDocument()
    expect(within(report).getByText('Contrast (AA)')).toBeInTheDocument()
    expect(within(report).getByText('Not measured: no colour pairs.')).toBeInTheDocument()
    expect(within(report).getAllByText('Not run').length).toBeGreaterThanOrEqual(2)
    expect(clerk.openReverification).not.toHaveBeenCalled()
  })

  it('a step-up 403 opens Clerk once and the upload is sent again', async () => {
    api.importTheme.mockRejectedValueOnce(stepUpError()).mockResolvedValueOnce(UPLOAD)
    await renderSection()
    chooseFile()

    expect(await screen.findByTestId('theme-upload-result')).toBeInTheDocument()
    expect(clerk.openReverification).toHaveBeenCalledTimes(1)
    expect(api.importTheme).toHaveBeenCalledTimes(2)
  })

  it('is off, with the reason, when private uploads are off here', async () => {
    api.getThemeSettings.mockResolvedValue(
      themeSettings({ privateUploads: { setting: 'off', source: 'workspace', default: 'on', platform: 'auto', effective: 'off' } }),
    )
    await renderSection()

    expect(await screen.findByText(UPLOADS_OFF)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: INSTALL_THEME })).toBeDisabled()
  })

  it('is off for an admin when only the owner may install', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ canInstall: false, installRole: 'owner' }))
    await renderSection('admin')

    expect(await screen.findByText(/only the workspace owner can add themes/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: INSTALL_THEME })).toBeDisabled()
  })
})

describe('update, rollback, uninstall and the default', () => {
  it('compares the pending version and applies the package the compare showed', async () => {
    api.getInstalledThemes.mockResolvedValue({
      installs: [installRow({ pendingPackageId: NEXT_PACKAGE_ID, pendingVersion: '1.1.0' })],
    })
    api.compareThemeUpdate.mockResolvedValue(COMPARISON)
    api.updateThemeInstall.mockResolvedValue(installRow({ version: '1.1.0' }))
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Review update' }))

    const compare = await screen.findByTestId('theme-update-compare')
    expect(api.compareThemeUpdate).toHaveBeenCalledWith(INSTALL_ID, NEXT_PACKAGE_ID)
    expect(within(compare).getByText('Version 1.0.0 → 1.1.0')).toBeInTheDocument()
    expect(within(compare).getByText('dist/entry.js')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: APPLY_UPDATE }))

    await waitFor(() => expect(api.updateThemeInstall).toHaveBeenCalledWith(INSTALL_ID, NEXT_PACKAGE_ID))
  })

  it('a 409 on Apply (the install already moved on) refetches the list and closes the compare', async () => {
    api.getInstalledThemes.mockResolvedValue({
      installs: [installRow({ pendingPackageId: NEXT_PACKAGE_ID, pendingVersion: '1.1.0' })],
    })
    api.compareThemeUpdate.mockResolvedValue(COMPARISON)
    api.updateThemeInstall.mockRejectedValue(Object.assign(new Error('moved on'), { status: 409, body: { detail: 'moved on' } }))
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Review update' }))
    await screen.findByTestId('theme-update-compare')
    fireEvent.click(screen.getByRole('button', { name: APPLY_UPDATE }))

    await waitFor(() => expect(api.getInstalledThemes).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByTestId('theme-update-compare')).toBeNull())
  })

  it('rolls back to the previous version', async () => {
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow({ previousPackageId: 'previous-1' })] })
    api.rollbackTheme.mockResolvedValue(installRow())
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Roll back' }))

    await waitFor(() => expect(api.rollbackTheme).toHaveBeenCalledWith(INSTALL_ID))
  })

  /** The question Remove asks, by the theme's name. */
  async function askToRemove(): Promise<HTMLElement> {
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Remove' }))
    return screen.findByRole('alertdialog', { name: 'Remove the theme Hello theme?' })
  }

  it('Remove asks first, by name, and says what members see and what is kept; Cancel changes nothing', async () => {
    const question = await askToRemove()
    expect(question).toHaveTextContent('Members who use it go back to the workspace default, or to Studio when there is none.')
    expect(question).toHaveTextContent('The looks saved for it are kept, and come back when the theme is added again.')

    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.uninstallTheme).not.toHaveBeenCalled()
  })

  it('Remove uninstalls the theme once it is confirmed, and closes', async () => {
    api.uninstallTheme.mockResolvedValue({ uninstalled: INSTALL_ID })
    const question = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(api.uninstallTheme).toHaveBeenCalledWith(INSTALL_ID))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('a refused removal says why once and keeps the question open', async () => {
    api.uninstallTheme.mockRejectedValue(Object.assign(new Error('refused'), { status: 403, body: { detail: 'Not allowed here.' } }))
    vi.mocked(toast.error).mockClear()
    const question = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1))
    expect(toast.error).toHaveBeenCalledWith('Not allowed here.')
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Remove' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })

  it('makes a reviewed theme the workspace default', async () => {
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow({ reviewed: true, private: false })] })
    api.setDefaultTheme.mockResolvedValue({ defaultInstallId: INSTALL_ID })
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Make default' }))

    await waitFor(() => expect(api.setDefaultTheme).toHaveBeenCalledWith(INSTALL_ID))
  })

  it('clears the workspace default', async () => {
    api.getInstalledThemes.mockResolvedValue({ installs: [installRow({ reviewed: true, private: false, isDefault: true })] })
    api.setDefaultTheme.mockResolvedValue({ defaultInstallId: null })
    const row = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: 'Clear default' }))

    await waitFor(() => expect(api.setDefaultTheme).toHaveBeenCalledWith(null))
  })
})

describe('the workspace theme settings (A-07e), each saved at once', () => {
  it('a step-up 403 on a change opens Clerk once and the change is sent again', async () => {
    api.putThemeSettings.mockRejectedValueOnce(stepUpError()).mockResolvedValueOnce(themeSettings({ membersMayChoose: false }))
    await renderSection()
    fireEvent.click(screen.getByRole('switch', { name: 'Members choose their own theme' }))

    await waitFor(() => expect(api.putThemeSettings).toHaveBeenCalledTimes(2))
    expect(api.putThemeSettings).toHaveBeenNthCalledWith(2, { membersMayChoose: false })
    expect(clerk.openReverification).toHaveBeenCalledTimes(1)
  })

  it("a refused change says the server's sentence and puts the switch back", async () => {
    const refused = 'Theme settings are busy.'
    api.putThemeSettings.mockRejectedValue(Object.assign(new Error('refused'), { status: 409, body: { detail: refused } }))
    vi.mocked(toast.error).mockClear()
    await renderSection()
    const choose = screen.getByRole('switch', { name: 'Members choose their own theme' })
    fireEvent.click(choose)

    expect(await screen.findByText(refused)).toBeInTheDocument()
    expect(choose).toHaveAttribute('aria-checked', 'true')
    expect(screen.getAllByText(refused)).toHaveLength(1)
    expect(toast.error).not.toHaveBeenCalled()
  })

  it('a change made says "Saved" beside the row, with no toast', async () => {
    api.putThemeSettings.mockResolvedValue(themeSettings({ membersMayChoose: false }))
    vi.mocked(toast.success).mockClear()
    await renderSection()
    fireEvent.click(screen.getByRole('switch', { name: 'Members choose their own theme' }))

    expect(await screen.findByText('Saved')).toBeInTheDocument()
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('locks private uploads when the platform switched them off, with the reason', async () => {
    api.getThemeSettings.mockResolvedValue(
      themeSettings({ privateUploads: { setting: null, source: 'default', default: 'on', platform: 'off', effective: 'off' } }),
    )
    await renderSection()

    expect(screen.getByRole('switch', { name: 'Private theme uploads' })).toBeDisabled()
    expect(within(screen.getByTestId('theme-private-uploads')).getByTestId('setting-row-locked')).toHaveTextContent(PLATFORM_OFF_LOCK)
  })

  it('pins an install to one of its versions', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ pins: [PIN] }))
    api.putThemeSettings.mockResolvedValue(themeSettings())
    await renderSection()
    fireEvent.change(screen.getByLabelText('Hello theme'), { target: { value: '1.0.0' } })

    await waitFor(() =>
      expect(api.putThemeSettings).toHaveBeenCalledWith({ pins: [{ installId: INSTALL_ID, version: '1.0.0' }] }),
    )
  })

  it('says Marketplace themes update themselves and a pin holds the version', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ pins: [PIN] }))
    await renderSection()

    expect(
      screen.getByText(
        'Marketplace themes update themselves to each new version. A pinned theme stays on that version until it is unpinned.',
      ),
    ).toBeInTheDocument()
  })

  it('the owner changes who may install', async () => {
    api.putThemeSettings.mockResolvedValue(themeSettings({ installRole: 'owner' }))
    await renderSection('owner')
    fireEvent.change(screen.getByLabelText('Who may add themes'), { target: { value: 'owner' } })

    await waitFor(() => expect(api.putThemeSettings).toHaveBeenCalledWith({ installRole: 'owner' }))
  })
})
