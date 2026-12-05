/**
 * PRD-293 US-408, US-211, §4.7, D32 — the operator's card "For the whole install" on Settings → Voice: drawn from
 * the one read (the switch, each secret as Set or Not set with when and by whom, the agent id's value), only for
 * the operator; the install's switch saved at once and alone; a secret never drawn, saved on its own with its own
 * Save and never sent empty; Remove asked once; the agent id saved with the section's Save and alone, marked
 * set here (also when the value shown is typed again on a row not set here), a refusal keeping the edit; the leave question with an unsaved agent id; the card's own failed read with Retry; the
 * reset with its confirm; an operator who only reads the workspace still changes the install.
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

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { INSTALL_READ_FAILED, NOT_SET_UP, RESET_TICK, WHO_DECIDES_OPERATOR } from '../copy'
import {
  SETTER, SET_DAY, byCategory, operatorAnswer, refusal, renderSection, voiceRows,
} from './voice-fixtures'

async function card() {
  return within(await screen.findByTestId('voice-install-card'))
}

async function part(testId: string) {
  return within(await screen.findByTestId(testId))
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

function answer(rows = voiceRows()) {
  voiceApi.getVoiceSettings.mockResolvedValue(operatorAnswer())
  settingsApi.getSettingsByCategory.mockResolvedValue(byCategory(rows))
}

beforeEach(() => {
  api.setWorkspaceVoiceLiveEnabled.mockReset()
  voiceApi.getVoiceSettings.mockReset()
  Object.values(settingsApi).forEach((fn) => fn.mockReset())
  settingsApi.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
  refreshWorkspace.mockReset()
  refreshWorkspace.mockResolvedValue(undefined)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Voice, the operator’s card, read', () => {
  it('draws the card for the whole install from the one read, each secret as Set or Not set with who set it', async () => {
    answer()
    renderSection(true)
    const install = await card()
    expect(install.getByTestId('install-chip')).toHaveTextContent('For the whole install')
    const live = await part('voice-install-switch')
    expect(live.getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    expect(live.getByText(`Last set ${SET_DAY} by ${SETTER}`)).toBeInTheDocument()
    expect(live.getByTestId('voice-not-set-up')).toHaveTextContent(NOT_SET_UP)
    const key = await part('voice-api-key')
    expect(key.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(key.getByTestId('secret-when')).toHaveTextContent(`${SET_DAY} by ${SETTER}`)
    expect((await part('voice-webhook-secret')).getByTestId('secret-state')).toHaveTextContent('Not set')
    expect(install.getByLabelText('Agent id')).toHaveValue('agent_fixture_id')
    expect(screen.getByTestId('voice-who-decides')).toHaveTextContent(WHO_DECIDES_OPERATOR)
    expect(saveBar()).toBeNull()
  })

  it('never draws a secret: the only password field is the empty one of the secret that is not set', async () => {
    answer()
    renderSection(true)
    await part('voice-webhook-secret')
    const fields = Array.from(document.querySelectorAll('input[type="password"]')) as HTMLInputElement[]
    expect(fields).toHaveLength(1)
    expect(fields[0]).toHaveValue('')
    expect(fields[0]).toHaveAccessibleName('New value for Webhook signing key')
  })

  it('says its own read failed, with Retry, while the workspace’s card stays; Retry reads again', async () => {
    voiceApi.getVoiceSettings.mockResolvedValue(operatorAnswer())
    settingsApi.getSettingsByCategory.mockRejectedValueOnce(new Error('offline'))
    renderSection(true)
    const install = await card()
    expect(await install.findByText(INSTALL_READ_FAILED)).toBeInTheDocument()
    expect(screen.getByTestId('voice-workspace-switch')).toBeInTheDocument()
    expect(screen.queryByTestId('voice-install-reset')).toBeNull()
    settingsApi.getSettingsByCategory.mockResolvedValue(byCategory(voiceRows()))
    fireEvent.click(install.getByRole('button', { name: 'Retry' }))
    expect(await install.findByTestId('voice-install-switch')).toBeInTheDocument()
  })

  it('gives an operator who only reads this workspace a working card and Save', async () => {
    answer()
    renderSection(true, true)
    expect(screen.queryByRole('switch', { name: 'Auto Live for this workspace' })).toBeNull()
    const live = await part('voice-install-switch')
    expect(live.getByRole('switch')).not.toBeDisabled()
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_new' } })
    expect(saveBar()).not.toBeNull()
  })
})

describe('Settings → Voice, the operator’s writes', () => {
  it('saves the install’s switch at once, that row alone, and reads again', async () => {
    answer()
    renderSection(true)
    const live = await part('voice-install-switch')
    await act(async () => { fireEvent.click(live.getByRole('switch')) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 1, value: 'false', set_here: true }])
    await waitFor(() => expect(settingsApi.getSettingsByCategory).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(voiceApi.getVoiceSettings).toHaveBeenCalledTimes(2))
    expect(saveBar()).toBeNull()
  })

  it('saves a secret on its own with its own Save, sends only that secret, and never sends it empty', async () => {
    answer()
    settingsApi.saveSecret.mockResolvedValue(undefined)
    renderSection(true)
    const secret = await part('voice-webhook-secret')
    const field = secret.getByLabelText('New value for Webhook signing key')
    const save = secret.getByRole('button', { name: 'Save secret' })
    expect(save).toBeDisabled()
    fireEvent.change(field, { target: { value: '   ' } })
    expect(save).toBeDisabled()
    fireEvent.change(field, { target: { value: 'whsec-new' } })
    expect(saveBar()).toBeNull()
    await act(async () => { fireEvent.click(save) })
    expect(settingsApi.saveSecret).toHaveBeenCalledOnce()
    expect(settingsApi.saveSecret).toHaveBeenCalledWith(3, 'whsec-new')
    expect(settingsApi.bulkUpdateSettings).not.toHaveBeenCalled()
    await waitFor(() => expect(voiceApi.getVoiceSettings).toHaveBeenCalledTimes(2))
  })

  it('a refused secret says the server’s sentence and keeps the field', async () => {
    answer()
    settingsApi.saveSecret.mockRejectedValue(refusal(403, 'Admin access required'))
    renderSection(true)
    const secret = await part('voice-webhook-secret')
    fireEvent.change(secret.getByLabelText('New value for Webhook signing key'), { target: { value: 'whsec-new' } })
    await act(async () => { fireEvent.click(secret.getByRole('button', { name: 'Save secret' })) })
    expect(await secret.findByRole('alert')).toHaveTextContent('Admin access required')
    expect(secret.getByTestId('secret-state')).toHaveTextContent('Not set')
  })

  it('replaces a saved key in an empty field, and removes one only after asking once', async () => {
    answer()
    settingsApi.removeSecret.mockResolvedValue(undefined)
    renderSection(true)
    const key = await part('voice-api-key')
    fireEvent.click(key.getByRole('button', { name: 'Replace' }))
    expect(key.getByLabelText('New value for Voice provider key')).toHaveValue('')
    fireEvent.click(key.getByRole('button', { name: 'Cancel' }))
    fireEvent.click(key.getByRole('button', { name: 'Remove' }))
    expect(settingsApi.removeSecret).not.toHaveBeenCalled()
    const ask = within(screen.getByTestId('remove-secret-confirm'))
    await act(async () => { fireEvent.click(ask.getByRole('button', { name: 'Remove' })) })
    expect(settingsApi.removeSecret).toHaveBeenCalledOnce()
    expect(settingsApi.removeSecret).toHaveBeenCalledWith(2)
  })

  it('saves the agent id with the section’s Save, alone, and no secret with it', async () => {
    answer()
    renderSection(true)
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: ' agent_new ' } })
    expect(saveBar()).toHaveTextContent('Auto Live for the install')
    expect(screen.getByTestId('voice-install-card')).toHaveTextContent('Unsaved')
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledOnce()
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 4, value: 'agent_new', set_here: true }])
    expect(settingsApi.saveSecret).not.toHaveBeenCalled()
  })

  it('saves the agent id it shows when typed again on a row not set here, so it becomes Set here', async () => {
    answer()
    renderSection(true)
    // A change event that sets the value the field already shows never reaches React: the person clears it first.
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: '' } })
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_fixture_id' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 4, value: 'agent_fixture_id', set_here: true }])
  })

  it('typing again the agent id a row set here holds is no change', async () => {
    answer(voiceRows().map((setting) => (setting.id === 4 ? { ...setting, source: 'here' } : setting)))
    renderSection(true)
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_new' } })
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_fixture_id' } })
    expect(saveBar()).toBeNull()
    expect(settingsApi.bulkUpdateSettings).not.toHaveBeenCalled()
  })

  it('a refused agent id says why and keeps the edit', async () => {
    answer()
    settingsApi.bulkUpdateSettings.mockRejectedValue(refusal(400, 'The agent id is not valid'))
    renderSection(true)
    const field = (await card()).getByLabelText('Agent id')
    fireEvent.change(field, { target: { value: 'agent_new' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(within(saveBar() as HTMLElement).getByRole('alert'))
      .toHaveTextContent('Agent id was not saved: The agent id is not valid.')
    expect(field).toHaveValue('agent_new')
  })

  it('asks before leaving the section with an unsaved agent id', async () => {
    answer()
    renderSection(true, false, <a href="/settings/socials">Socials</a>)
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_new' } })
    fireEvent.click(screen.getByText('Socials'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Voice has unsaved changes on Auto Live for the install. Save them before you leave?'))
      .toBeInTheDocument()
  })

  it('resets the install’s rows after the confirm lists what changes and the box is ticked', async () => {
    answer(voiceRows('true', 'agent_fixture_id'))
    settingsApi.resetSettingsToDefaults.mockResolvedValue({ message: 'ok', settings: [] })
    renderSection(true)
    const reset = within(await screen.findByTestId('voice-install-reset'))
    expect(reset.getByText('2 settings go back to their defaults. You are asked first.')).toBeInTheDocument()
    fireEvent.click(reset.getByRole('button', { name: 'Reset to defaults' }))
    const box = within(screen.getByTestId('confirm-with-tick'))
    const items = within(box.getByTestId('confirm-changes')).getAllByRole('listitem').map((item) => item.textContent)
    expect(items).toEqual(['Auto Live for this install', 'Agent id'])
    expect(box.getByRole('button', { name: 'Reset' })).toBeDisabled()
    fireEvent.click(box.getByRole('checkbox', { name: RESET_TICK }))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Reset' })) })
    expect(settingsApi.resetSettingsToDefaults).toHaveBeenCalledWith('voice')
  })

  it('keeps the reset waiting when every row is at its default', async () => {
    answer()
    renderSection(true)
    const reset = within(await screen.findByTestId('voice-install-reset'))
    expect(reset.getByRole('button', { name: 'Reset to defaults' })).toBeDisabled()
  })
})

describe('Settings → Voice, typing while a save is out', () => {
  it('keeps an agent id typed during the save, unsaved, and clears only what was sent', async () => {
    answer()
    let finish: () => void = () => undefined
    settingsApi.bulkUpdateSettings.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ message: 'ok', settings: [] }) }))
    renderSection(true)
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_new' } })
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    fireEvent.change((await card()).getByLabelText('Agent id'), { target: { value: 'agent_newer' } })
    await act(async () => { finish() })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 4, value: 'agent_new', set_here: true }])
    expect(((await card()).getByLabelText('Agent id') as HTMLInputElement).value).toBe('agent_newer')
    expect(saveBar()).not.toBeNull()
  })
})
