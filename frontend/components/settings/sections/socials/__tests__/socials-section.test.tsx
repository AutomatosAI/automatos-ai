/**
 * PRD-293 US-408 — Settings → Socials on the section frame: the workspace's switch drawn from the workspace's
 * read and saved at once; locked while the install has Socials off; read-only as words with who can change it;
 * the failed card with Retry when the workspace's read fails, and the loading shape while it is out; no Save bar,
 * as nothing takes part in a Save. For the operator: the card "For the whole install" with the install's switch,
 * saved alone; its own failed read with Retry while the workspace's card stays; the missing row; the reset with
 * its confirm. A person who is not the operator never reads the install's rows.
 */
import type { ReactElement } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ setWorkspaceSocialsEnabled: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(),
  bulkUpdateSettings: vi.fn(),
  resetSettingsToDefaults: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  current: { workspace: null as unknown, isLoading: false, error: null as Error | null },
  refreshWorkspace: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/api/system-settings', () => settingsApi)
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ ...workspaceState.current, refreshWorkspace: workspaceState.refreshWorkspace }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/socials',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { LOCKED_BY_OPERATOR } from '@/components/settings/parts/parts-copy'
import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  ASK_A_MANAGER, INSTALL_READ_FAILED, INSTALL_ROW_MISSING, RESET_TICK, WHO_DECIDES_OPERATOR, WHO_DECIDES_WORKSPACE,
} from '../copy'
import { SocialsSection } from '../socials-section'

function answerWorkspace(socials: { available: boolean; enabled: boolean }, role = 'owner') {
  workspaceState.current = {
    workspace: { id: 'ws-1', name: 'Acme', slug: 'acme', plan: 'basic', role, planLimits: {}, socials },
    isLoading: false,
    error: null,
  }
}

function row(id: number, key: string, value: string, defaultValue: string): SystemSetting {
  return {
    id, category: 'socials', key, value, value_type: 'string', description: null, is_sensitive: false,
    is_required: true, default_value: defaultValue, validation_rules: null, created_at: '2026-09-23T00:00:00Z',
    updated_at: '2026-09-23T00:00:00Z', created_by: 'seed',
  }
}

function answerInstall(rows: SystemSetting[]) {
  settingsApi.getSettingsByCategory.mockResolvedValue(
    rows.length ? [{ category: 'socials', settings: rows, total_count: rows.length }] : [],
  )
}

const AT_DEFAULTS = [row(7, 'enabled', 'false', 'false'), row(8, 'media_actions', '{}', '{}'), row(9, 'post_actions', '[]', '[]')]

function section(isOperator: boolean, readOnly = false): ReactElement {
  return <SocialsSection isOperator={isOperator} readOnly={readOnly} />
}

function workspaceSwitch() {
  return within(screen.getByTestId('socials-workspace-switch'))
}

async function installCard() {
  return within(await screen.findByTestId('socials-install-card'))
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

beforeEach(() => {
  api.setWorkspaceSocialsEnabled.mockReset()
  settingsApi.getSettingsByCategory.mockReset()
  settingsApi.bulkUpdateSettings.mockReset()
  settingsApi.resetSettingsToDefaults.mockReset()
  workspaceState.refreshWorkspace.mockReset()
  workspaceState.refreshWorkspace.mockResolvedValue(undefined)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Socials, the workspace', () => {
  it('draws the switch from the read, with no Save bar, and never reads the install for a manager', () => {
    answerWorkspace({ available: true, enabled: true })
    render(section(false))
    expect(workspaceSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    expect(workspaceSwitch().getByText('This workspace drafts, approves and publishes posts.')).toBeInTheDocument()
    expect(screen.queryByTestId('socials-install-card')).toBeNull()
    expect(screen.queryByTestId('socials-install-reset')).toBeNull()
    expect(screen.getByTestId('socials-who-decides')).toHaveTextContent(WHO_DECIDES_WORKSPACE)
    expect(settingsApi.getSettingsByCategory).not.toHaveBeenCalled()
    expect(saveBar()).toBeNull()
  })

  it('saves the switch at once, reads the workspace again and says Saved', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.setWorkspaceSocialsEnabled.mockResolvedValue({ status: 'saved' })
    render(section(false))
    await act(async () => { fireEvent.click(workspaceSwitch().getByRole('switch')) })
    expect(api.setWorkspaceSocialsEnabled).toHaveBeenCalledWith(false)
    expect(workspaceState.refreshWorkspace).toHaveBeenCalledTimes(1)
    expect(await workspaceSwitch().findByText('Saved')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('a refused save says why and puts the switch back', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.setWorkspaceSocialsEnabled.mockRejectedValue(Object.assign(new Error('Only an owner or admin can do this.'), { status: 403 }))
    render(section(false))
    await act(async () => { fireEvent.click(workspaceSwitch().getByRole('switch')) })
    expect(await workspaceSwitch().findByRole('alert')).toHaveTextContent('Only an owner or admin can do this.')
    expect(workspaceSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    expect(workspaceState.refreshWorkspace).not.toHaveBeenCalled()
  })

  it('locks the switch, Off, while the install has Socials off, whatever the workspace stored', () => {
    answerWorkspace({ available: false, enabled: true })
    render(section(false))
    expect(screen.getByTestId('socials-workspace-switch')).toHaveAttribute('data-locked', 'true')
    expect(workspaceSwitch().getByText(LOCKED_BY_OPERATOR)).toBeInTheDocument()
    expect(workspaceSwitch().getByRole('switch')).toBeDisabled()
    expect(workspaceSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'false')
  })

  it('draws the state as words for an editor or viewer, with who can change it, and no switch or Save', () => {
    answerWorkspace({ available: true, enabled: true }, 'viewer')
    render(section(false, true))
    expect(workspaceSwitch().getByTestId('setting-row-value')).toHaveTextContent('On')
    expect(workspaceSwitch().getByText(ASK_A_MANAGER)).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it('shows the loading shape while the workspace is read', () => {
    workspaceState.current = { workspace: null, isLoading: true, error: null }
    render(section(false))
    expect(screen.getByTestId('page-loading')).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('shows the failed card with Retry and no switch when the read fails; Retry reads again', () => {
    workspaceState.current = { workspace: null, isLoading: false, error: new Error('offline') }
    const view = render(section(false))
    expect(screen.getByText('Socials did not load')).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(saveBar()).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(workspaceState.refreshWorkspace).toHaveBeenCalledTimes(1)
    answerWorkspace({ available: true, enabled: false })
    view.rerender(section(false))
    expect(workspaceSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'false')
  })
})

describe('Settings → Socials, the operator’s card', () => {
  it('draws the install’s switch in the card for the whole install, and saves that row alone', async () => {
    answerWorkspace({ available: false, enabled: false })
    answerInstall(AT_DEFAULTS)
    settingsApi.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
    render(section(true))
    const card = await installCard()
    expect(card.getByTestId('install-chip')).toHaveTextContent('For the whole install')
    const install = within(await card.findByTestId('socials-install-switch'))
    expect(install.getByRole('switch')).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByTestId('socials-who-decides')).toHaveTextContent(WHO_DECIDES_OPERATOR)
    await act(async () => { fireEvent.click(install.getByRole('switch')) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 7, value: 'true', set_here: true }])
    await waitFor(() => expect(settingsApi.getSettingsByCategory).toHaveBeenCalledTimes(2))
    expect(workspaceState.refreshWorkspace).toHaveBeenCalledTimes(1)
    expect(saveBar()).toBeNull()
  })

  it('says its own read failed, with Retry, while the workspace’s card stays; Retry reads again', async () => {
    answerWorkspace({ available: true, enabled: true })
    settingsApi.getSettingsByCategory.mockRejectedValueOnce(new Error('offline'))
    render(section(true))
    const card = await installCard()
    expect(await card.findByText(INSTALL_READ_FAILED)).toBeInTheDocument()
    expect(workspaceSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    expect(screen.queryByTestId('socials-install-reset')).toBeNull()
    answerInstall(AT_DEFAULTS)
    fireEvent.click(card.getByRole('button', { name: 'Retry' }))
    expect(await card.findByTestId('socials-install-switch')).toBeInTheDocument()
  })

  it('says how to add the install’s row when it has not been seeded', async () => {
    answerWorkspace({ available: false, enabled: false })
    answerInstall([])
    render(section(true))
    expect(await (await installCard()).findByText(INSTALL_ROW_MISSING)).toBeInTheDocument()
  })

  it('resets the install’s rows after the confirm lists what changes and the box is ticked', async () => {
    answerWorkspace({ available: true, enabled: true })
    answerInstall([row(7, 'enabled', 'true', 'false'), row(8, 'media_actions', '{}', '{}'), row(9, 'post_actions', '[]', '[]')])
    settingsApi.resetSettingsToDefaults.mockResolvedValue({ message: 'ok', settings: [] })
    render(section(true))
    const reset = within(await screen.findByTestId('socials-install-reset'))
    expect(reset.getByText('1 setting goes back to its default. You are asked first.')).toBeInTheDocument()
    fireEvent.click(reset.getByRole('button', { name: 'Reset to defaults' }))
    const box = within(screen.getByTestId('confirm-with-tick'))
    const items = within(box.getByTestId('confirm-changes')).getAllByRole('listitem').map((item) => item.textContent)
    expect(items).toEqual(['Socials for this install'])
    expect(box.getByRole('button', { name: 'Reset' })).toBeDisabled()
    fireEvent.click(box.getByRole('checkbox', { name: RESET_TICK }))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Reset' })) })
    expect(settingsApi.resetSettingsToDefaults).toHaveBeenCalledWith('socials')
    expect(workspaceState.refreshWorkspace).toHaveBeenCalledTimes(1)
  })

  it('keeps the reset waiting when every row is at its default', async () => {
    answerWorkspace({ available: false, enabled: false })
    answerInstall(AT_DEFAULTS)
    render(section(true))
    const reset = within(await screen.findByTestId('socials-install-reset'))
    expect(reset.getByRole('button', { name: 'Reset to defaults' })).toBeDisabled()
  })
})
