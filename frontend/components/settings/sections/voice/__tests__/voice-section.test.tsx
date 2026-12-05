/**
 * PRD-293 US-408, US-211 — Settings → Voice for a workspace's people, on the section frame: the workspace's Auto
 * Live switch drawn from the one read and saved at once (`{voice_live: {enabled}}`, then the section and the
 * workspace read again); a refused save says why in words and puts the switch back; locked while the install
 * has Auto Live off, and while the plan has none; read-only as words with who can change it; the loading shape;
 * the failed card with Retry, which reads again; the month's facts; no Save bar and no install card for anyone
 * but the operator, whose rows are never read.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ setWorkspaceVoiceLiveEnabled: vi.fn() }))
const voiceApi = vi.hoisted(() => ({ getVoiceSettings: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(),
  bulkUpdateSettings: vi.fn(),
  resetSettingsToDefaults: vi.fn(),
  saveSecret: vi.fn(),
  removeSecret: vi.fn(),
}))
const refreshWorkspace = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/voice/live/settings-read', () => voiceApi)
vi.mock('@/lib/api/system-settings', () => settingsApi)
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ refreshWorkspace }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/voice',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { LOCKED_BY_OPERATOR } from '@/components/settings/parts/parts-copy'
import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LIVE_REASON_SENTENCES } from '@/lib/voice/live/refusal'
import { ASK_A_MANAGER, WHO_DECIDES_WORKSPACE } from '../copy'
import { refusal, renderSection, voiceAnswer } from './voice-fixtures'

async function workspaceSwitch() {
  return within(await screen.findByTestId('voice-workspace-switch'))
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

beforeEach(() => {
  api.setWorkspaceVoiceLiveEnabled.mockReset()
  voiceApi.getVoiceSettings.mockReset()
  Object.values(settingsApi).forEach((fn) => fn.mockReset())
  refreshWorkspace.mockReset()
  refreshWorkspace.mockResolvedValue(undefined)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Voice, the workspace', () => {
  it('draws the switch and the month from the one read, with no Save bar, and never reads the install', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ retell_voice_id: 'voice_fixture' }))
    renderSection(false)
    const row = await workspaceSwitch()
    expect(row.getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    expect(row.getByText(/can start a live call with Auto/)).toBeInTheDocument()
    expect(screen.getByTestId('voice-who-decides')).toHaveTextContent(WHO_DECIDES_WORKSPACE)
    const month = screen.getByTestId('voice-month')
    expect(month).toHaveTextContent('12 of 100 minutes used.')
    expect(month).toHaveTextContent('A call lasts at most 15 minutes.')
    expect(month).toHaveTextContent('Voice: voice_fixture')
    expect(screen.queryByTestId('voice-install-card')).toBeNull()
    expect(screen.queryByTestId('voice-install-reset')).toBeNull()
    expect(settingsApi.getSettingsByCategory).not.toHaveBeenCalled()
    expect(saveBar()).toBeNull()
  })

  it('saves the switch at once as today, reads the section and the workspace again and says Saved', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer())
    api.setWorkspaceVoiceLiveEnabled.mockResolvedValue({ status: 'saved', voice_live: { enabled: false } })
    renderSection(false)
    const row = await workspaceSwitch()
    await act(async () => { fireEvent.click(row.getByRole('switch')) })
    expect(api.setWorkspaceVoiceLiveEnabled).toHaveBeenCalledWith(false)
    await waitFor(() => expect(voiceApi.getVoiceSettings).toHaveBeenCalledTimes(2))
    expect(refreshWorkspace).toHaveBeenCalledTimes(1)
    expect(await row.findByText('Saved')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('a refused save says the server’s sentence and puts the switch back', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ workspace_enabled: false }))
    api.setWorkspaceVoiceLiveEnabled.mockRejectedValue(refusal(403, 'Only an owner or admin can do this.'))
    renderSection(false)
    const row = await workspaceSwitch()
    await act(async () => { fireEvent.click(row.getByRole('switch')) })
    expect(await row.findByRole('alert')).toHaveTextContent('Only an owner or admin can do this.')
    expect(row.getByRole('switch')).toHaveAttribute('aria-checked', 'false')
    expect(refreshWorkspace).not.toHaveBeenCalled()
  })

  it('says a coded refusal in words, never as its code', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ workspace_enabled: false }))
    api.setWorkspaceVoiceLiveEnabled.mockRejectedValue(
      refusal(403, { code: 'voice_live_plan_required', message: 'plan' }),
    )
    renderSection(false)
    const row = await workspaceSwitch()
    await act(async () => { fireEvent.click(row.getByRole('switch')) })
    const alert = await row.findByRole('alert')
    expect(alert).toHaveTextContent(LIVE_REASON_SENTENCES.voice_live_plan_required)
    expect(alert).not.toHaveTextContent('voice_live_plan_required')
  })

  it('locks the switch, Off, while the install has Auto Live off, whatever the workspace stored', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ platform_enabled: false, reason: 'voice_live_platform_off' }))
    renderSection(false)
    const row = await workspaceSwitch()
    expect(screen.getByTestId('voice-workspace-switch')).toHaveAttribute('data-locked', 'true')
    expect(row.getByText(LOCKED_BY_OPERATOR)).toBeInTheDocument()
    expect(row.getByRole('switch')).toBeDisabled()
    expect(row.getByRole('switch')).toHaveAttribute('aria-checked', 'false')
  })

  it('locks the switch, Off, with the plan’s sentence while the plan has no Auto Live', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ available: false, reason: 'voice_live_plan_required' }))
    renderSection(false)
    const row = await workspaceSwitch()
    expect(row.getByText(LIVE_REASON_SENTENCES.voice_live_plan_required)).toBeInTheDocument()
    expect(row.getByRole('switch')).toBeDisabled()
    expect(row.getByRole('switch')).toHaveAttribute('aria-checked', 'false')
    expect(api.setWorkspaceVoiceLiveEnabled).not.toHaveBeenCalled()
  })

  it('draws the state as words for an editor or viewer, with who can change it, and no control or Save', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer())
    renderSection(false, true)
    const row = await workspaceSwitch()
    expect(row.getByTestId('setting-row-value')).toHaveTextContent('On')
    expect(row.getByText(ASK_A_MANAGER)).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it('shows the loading shape while the read is out', () => {
    voiceApi.getVoiceSettings.mockReturnValue(new Promise(() => undefined))
    renderSection(false)
    expect(screen.getByTestId('page-loading')).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('shows the failed card with Retry and no switch when the read fails; Retry reads again', async () => {
    voiceApi.getVoiceSettings.mockRejectedValueOnce(new Error('offline'))
    renderSection(false)
    expect(await screen.findByText('Voice did not load')).toBeInTheDocument()
    expect(screen.queryByRole('switch')).toBeNull()
    expect(saveBar()).toBeNull()
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer({ workspace_enabled: false }))
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    const row = await workspaceSwitch()
    expect(voiceApi.getVoiceSettings).toHaveBeenCalledTimes(2)
    expect(row.getByRole('switch')).toHaveAttribute('aria-checked', 'false')
  })

  it('draws no install card for a person the server answers no card for, even marked operator', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(voiceAnswer())
    settingsApi.getSettingsByCategory.mockResolvedValue([])
    renderSection(true)
    await workspaceSwitch()
    expect(screen.queryByTestId('voice-install-card')).toBeNull()
    expect(saveBar()).toBeNull()
  })
})
