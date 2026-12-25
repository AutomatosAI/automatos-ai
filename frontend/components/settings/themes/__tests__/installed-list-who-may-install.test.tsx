/**
 * The Marketplace's installed themes: a manager the workspace's "who may install" leaves out sees no Review update and
 * no Roll back, which the server would refuse; Make default and Remove stay.
 */
import { screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getInstalledThemes: vi.fn(), getThemeSettings: vi.fn(), getActiveTheme: vi.fn(), setDefaultTheme: vi.fn(),
  rollbackTheme: vi.fn(), uninstallTheme: vi.fn(), compareThemeUpdate: vi.fn(), updateThemeInstall: vi.fn(),
  optInTheme: vi.fn(), putThemeChoice: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'admin' } }),
}))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => ({ setStyle: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { InstalledList } from '../installed-list'
import { INSTALL_ID, NEXT_PACKAGE_ID, PACKAGE_ID, installRow, renderWithQuery, themeSettings } from './theme-fixtures'

const WITH_UPDATE = installRow({ private: false, pendingPackageId: NEXT_PACKAGE_ID, previousPackageId: PACKAGE_ID })

async function actionNames(): Promise<(string | null)[]> {
  renderWithQuery(<InstalledList canManage />)
  const row = within(await screen.findByTestId(`installed-theme-${INSTALL_ID}`))
  await waitFor(() => expect(api.getThemeSettings).toHaveBeenCalled())
  return within(row.getByTestId('theme-manage-actions')).getAllByRole('button').map((button) => button.textContent)
}

beforeEach(() => {
  Object.values(api).forEach((mock) => mock.mockReset())
  api.getInstalledThemes.mockResolvedValue({ installs: [WITH_UPDATE] })
  api.getActiveTheme.mockResolvedValue({ choice: 'studio', theme: null })
})

describe('the installed themes, for a manager', () => {
  it('who may not install sees no Review update and no Roll back', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings({ installRole: 'owner', canInstall: false }))
    expect(await actionNames()).toEqual(['Make default', 'Remove'])
  })

  it('who may install sees both', async () => {
    api.getThemeSettings.mockResolvedValue(themeSettings())
    await actionNames()
    expect(await screen.findByRole('button', { name: 'Review update' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Roll back' })).toBeInTheDocument()
  })
})
