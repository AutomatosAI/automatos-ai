/**
 * PRD-293 US-408 — Settings → Socials on the section frame: the workspace's switch drawn from the workspace's
 * read and saved at once; locked while the install has Socials off; read-only as words with who can change it;
 * the failed card with Retry when the workspace's read fails, and the loading shape while it is out; no Save bar
 * for a switch. For the operator: the card "For the whole install" with the install's switch, saved alone; its own
 * failed read with Retry while the workspace's card stays; the missing row; the reset with its confirm. A person
 * who is not the operator never reads the install's rows.
 *
 * PRD-315 — series approval, saved at once, and the monthly media cap, saved alone with the section's Save: both
 * drawn only while Socials is on; the cap's own failed read; an amount the server would refuse; read-only as words.
 */
import type { ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  setWorkspaceSocialsEnabled: vi.fn(), setWorkspaceSeriesApproval: vi.fn(), getSocialMediaTools: vi.fn(),
  updateSocialMediaTools: vi.fn(),
}))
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
import { WHO_CAN_CHANGE } from '@/components/settings/sections/auto/copy'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { mediaToolsKey } from '@/hooks/use-media-tools'
import type { SystemSetting } from '@/lib/api/system-settings'
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'
import {
  ASK_A_MANAGER, INSTALL_READ_FAILED, INSTALL_ROW_MISSING, MEDIA_CAP_FAILED, MEDIA_CAP_UNREADABLE, NOT_A_CAP, RESET_TICK,
  SOCIALS_OFF_LINE, TURN_ON_TO_SAVE, WHO_DECIDES_OPERATOR, WHO_DECIDES_WORKSPACE,
} from '../copy'
import { SocialsSection } from '../socials-section'

function answerWorkspace(socials: { available: boolean; enabled: boolean; series_approval?: boolean }, role = 'owner', id = 'ws-1') {
  workspaceState.current = {
    workspace: { id, name: 'Acme', slug: 'acme', plan: 'basic', role, planLimits: {}, socials },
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

function mediaTools(monthlyUsd: number, problem: string | null = null): SocialMediaToolsResponse {
  return {
    toolkits: [],
    offered: { images: [], ai_images: [], footage: [], voice: [] },
    defaults: { images: 'templates', ai_images: 'templates', footage: 'templates', voice: 'kokoro' },
    caps: { monthly_usd: monthlyUsd, per_post_usd: 10, problem },
    spend: { month_usd: 4.2, period_end: '2027-01-01T00:00:00+00:00' },
  }
}

let client: QueryClient

function section(isOperator: boolean, readOnly = false): ReactElement {
  return (
    <QueryClientProvider client={client}>
      <SocialsSection isOperator={isOperator} readOnly={readOnly} />
    </QueryClientProvider>
  )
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
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  for (const call of Object.values(api)) call.mockReset()
  api.getSocialMediaTools.mockResolvedValue(mediaTools(30))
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

describe('Settings → Socials, series approval (PRD-315)', () => {
  const seriesSwitch = () => within(screen.getByTestId('socials-series-switch'))

  it('shows the workspace’s switch, saves it at once and reads the workspace again', async () => {
    answerWorkspace({ available: true, enabled: true, series_approval: false })
    api.setWorkspaceSeriesApproval.mockResolvedValue({ status: 'saved' })
    render(section(false))
    expect(seriesSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'false')
    await act(async () => { fireEvent.click(seriesSwitch().getByRole('switch')) })
    expect(api.setWorkspaceSeriesApproval).toHaveBeenCalledWith(true)
    expect(api.setWorkspaceSocialsEnabled).not.toHaveBeenCalled()
    expect(workspaceState.refreshWorkspace).toHaveBeenCalledTimes(1)
    expect(saveBar()).toBeNull()
  })

  it('a refused save says why and puts the switch back', async () => {
    answerWorkspace({ available: true, enabled: true, series_approval: true })
    api.setWorkspaceSeriesApproval.mockRejectedValue(Object.assign(new Error('Only an owner or admin can do this.'), { status: 403 }))
    render(section(false))
    await act(async () => { fireEvent.click(seriesSwitch().getByRole('switch')) })
    expect(await seriesSwitch().findByRole('alert')).toHaveTextContent('Only an owner or admin can do this.')
    expect(seriesSwitch().getByRole('switch')).toHaveAttribute('aria-checked', 'true')
  })
})

describe('Settings → Socials, the monthly media cap (PRD-315)', () => {
  const capRow = () => within(screen.getByTestId('socials-media-cap'))
  const capBox = () => screen.findByRole('textbox', { name: 'Media spend a month' })
  const type = (box: HTMLElement, value: string) => fireEvent.change(box, { target: { value } })
  const save = async () => {
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
  }

  it('shows the cap with this month’s spend, and has nothing to save until it is changed', async () => {
    answerWorkspace({ available: true, enabled: true })
    render(section(false))
    expect(await capBox()).toHaveValue('30')
    expect(screen.getByTestId('socials-media-spent')).toHaveTextContent('Spent this month: $4.20 of $30.00. Resets 1 Jan 2027, 00:00 UTC.')
    expect(saveBar()).toBeNull()
  })

  it('saves the monthly cap alone, and keeps the answer where the Brand kit reads it', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.updateSocialMediaTools.mockResolvedValue(mediaTools(45.5))
    render(section(false))
    type(await capBox(), '45.50')
    await save()
    expect(api.updateSocialMediaTools).toHaveBeenCalledTimes(1)
    expect(api.updateSocialMediaTools).toHaveBeenCalledWith({ monthly_cap_usd: 45.5 })
    await waitFor(() => expect(saveBar()).toBeNull())
    expect(await capBox()).toHaveValue('45.5')
    expect(client.getQueryData(mediaToolsKey('ws-1'))).toEqual(mediaTools(45.5))
  })

  it('a read that set out before the save does not put the old amount back', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.updateSocialMediaTools.mockResolvedValue(mediaTools(45))
    render(section(false))
    type(await capBox(), '45')
    let answerLate: (tools: SocialMediaToolsResponse) => void = () => undefined
    api.getSocialMediaTools.mockReturnValueOnce(new Promise<SocialMediaToolsResponse>((resolve) => { answerLate = resolve }))
    act(() => { void client.invalidateQueries({ queryKey: mediaToolsKey('ws-1') }) })
    expect(api.getSocialMediaTools).toHaveBeenCalledTimes(2)
    await save()
    await waitFor(() => expect(saveBar()).toBeNull())
    await act(async () => { answerLate(mediaTools(30)) })
    expect(await capBox()).toHaveValue('45')
    expect(client.getQueryData(mediaToolsKey('ws-1'))).toEqual(mediaTools(45))
  })

  it('takes 0, which stops paid media', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.updateSocialMediaTools.mockResolvedValue(mediaTools(0))
    render(section(false))
    type(await capBox(), '0')
    await save()
    expect(api.updateSocialMediaTools).toHaveBeenCalledWith({ monthly_cap_usd: 0 })
  })

  it.each(['', '-1', 'lots', '4.555', '100001'])('does not save %j, and says what an amount is', async (typed) => {
    answerWorkspace({ available: true, enabled: true })
    render(section(false))
    type(await capBox(), typed)
    expect(capRow().getByRole('alert')).toHaveTextContent(NOT_A_CAP)
    expect(await capBox()).toHaveAccessibleDescription(expect.stringContaining(NOT_A_CAP))
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeDisabled()
    expect(api.updateSocialMediaTools).not.toHaveBeenCalled()
  })

  it('a refused save keeps what was typed and says why', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.updateSocialMediaTools.mockRejectedValue(Object.assign(new Error('Only an owner or admin can do this.'), { status: 403 }))
    render(section(false))
    type(await capBox(), '45')
    await save()
    expect(await screen.findByTestId('save-bar-failure')).toHaveTextContent('Only an owner or admin can do this.')
    expect(await capBox()).toHaveValue('45')
  })

  it('a saved amount that cannot be read spends nothing: the row says so, and 0 can be saved over it', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.getSocialMediaTools.mockResolvedValue(mediaTools(0, 'not a number of dollars'))
    api.updateSocialMediaTools.mockResolvedValue(mediaTools(0))
    render(section(false))
    expect(await capBox()).toHaveValue('')
    expect(screen.getByTestId('socials-media-cap-problem')).toHaveTextContent(MEDIA_CAP_UNREADABLE)
    expect(capRow().queryByRole('alert')).toBeNull()
    expect(saveBar()).toBeNull()
    type(await capBox(), '0')
    await save()
    expect(api.updateSocialMediaTools).toHaveBeenCalledWith({ monthly_cap_usd: 0 })
    await waitFor(() => expect(screen.queryByTestId('socials-media-cap-problem')).toBeNull())
  })

  it('keeps an unsaved amount, with Save off and why, while Socials is turned off; never for another workspace', async () => {
    answerWorkspace({ available: true, enabled: true })
    const view = render(section(false))
    type(await capBox(), '45')
    expect(saveBar()).not.toBeNull()
    answerWorkspace({ available: true, enabled: false })
    view.rerender(section(false))
    expect(screen.getByTestId('socials-off-line')).toBeInTheDocument()
    expect(screen.getByTestId('save-bar-blocked')).toHaveTextContent(TURN_ON_TO_SAVE)
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeDisabled()
    answerWorkspace({ available: true, enabled: true })
    view.rerender(section(false))
    expect(await capBox()).toHaveValue('45')
    expect(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })).toBeEnabled()
    answerWorkspace({ available: true, enabled: true }, 'owner', 'ws-2')
    view.rerender(section(false))
    expect(await capBox()).toHaveValue('30')
    expect(saveBar()).toBeNull()
  })

  it('a failed read says so with Retry, shows no amount, and leaves the switches in use', async () => {
    answerWorkspace({ available: true, enabled: true })
    api.getSocialMediaTools.mockRejectedValueOnce(new Error('offline'))
    render(section(false))
    expect(await screen.findByText(MEDIA_CAP_FAILED)).toBeInTheDocument()
    expect(capRow().queryByRole('textbox')).toBeNull()
    expect(workspaceSwitch().getByRole('switch')).toBeEnabled()
    fireEvent.click(capRow().getByRole('button', { name: 'Retry' }))
    expect(await capBox()).toHaveValue('30')
  })
})

describe('Settings → Socials, who and when (PRD-315)', () => {
  it('an editor or viewer reads both as words, with who can change them', async () => {
    answerWorkspace({ available: true, enabled: true, series_approval: true }, 'viewer')
    render(section(false, true))
    expect(await screen.findByText('$30.00 a month')).toBeInTheDocument()
    expect(within(screen.getByTestId('socials-media-cap')).getByText(WHO_CAN_CHANGE)).toBeInTheDocument()
    const series = within(screen.getByTestId('socials-series-switch'))
    expect(series.getByTestId('setting-row-value')).toHaveTextContent('On')
    expect(series.getByText(WHO_CAN_CHANGE)).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it.each([{ available: true, enabled: false }, { available: false, enabled: true }])(
    'while Socials is off (%j) one line says where they are, a search lands on it, and the cap is not asked for',
    (socials) => {
      answerWorkspace(socials)
      render(section(false))
      const line = screen.getByTestId('socials-off-line')
      expect(line).toHaveTextContent(SOCIALS_OFF_LINE)
      expect(screen.queryByTestId('socials-series-switch')).toBeNull()
      expect(screen.queryByTestId('socials-media-cap')).toBeNull()
      for (const key of ['socials.series_approval', 'socials.media_monthly_cap_usd']) {
        expect(line).toContainElement(document.getElementById(settingAnchor('workspace', key)))
      }
      expect(api.getSocialMediaTools).not.toHaveBeenCalled()
    },
  )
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
