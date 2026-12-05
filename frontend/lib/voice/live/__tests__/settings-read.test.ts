// Settings → Voice in one read (lib/voice/live/settings-read.ts, PRD-293 US-211): both switches for everyone, the
// install card for the operator only, and a failed or foreign answer thrown, never drawn from defaults.
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: api.request } }))

import { LIVE_STATUS_PATH } from '@/lib/voice/host/availability'
import { getVoiceSettings, type VoiceInstallCard } from '@/lib/voice/live/settings-read'

const SET = { set_at: '2026-12-05T09:30:00+00:00', set_by_name: 'Install Operator' }
const CARD: VoiceInstallCard = {
  armed: true,
  live_enabled: { on: false, ...SET },
  retell_api_key: { is_set: true, ...SET },
  retell_webhook_secret: { is_set: false, set_at: null, set_by_name: null },
  retell_agent_id: { value: 'agent_fixture_id', is_set: true, ...SET },
}
const MEMBER_ANSWER = {
  available: false,
  reason: 'voice_live_platform_off',
  platform_enabled: false,
  workspace_enabled: true,
  retell_voice_id: null,
  used_minutes: 0,
  cap_minutes: 100,
  active_calls: 0,
  max_call_minutes: 15,
  viewer_is_admin: false,
  install: null,
}

afterEach(() => {
  api.request.mockReset()
})

describe('getVoiceSettings', () => {
  it('reads both switches for a member, with no install card', async () => {
    api.request.mockResolvedValue(MEMBER_ANSWER)
    const read = await getVoiceSettings()
    expect(api.request).toHaveBeenCalledWith(LIVE_STATUS_PATH)
    expect(read.platform_enabled).toBe(false)
    expect(read.workspace_enabled).toBe(true)
    expect(read.install).toBeNull()
  })

  it("keeps the operator's install card as the server sends it", async () => {
    api.request.mockResolvedValue({ ...MEMBER_ANSWER, viewer_is_admin: true, install: CARD })
    const read = await getVoiceSettings()
    expect(read.install).toEqual(CARD)
  })

  it('reads a missing card as none', async () => {
    const withoutCard = Object.fromEntries(Object.entries(MEMBER_ANSWER).filter(([key]) => key !== 'install'))
    api.request.mockResolvedValue(withoutCard)
    await expect(getVoiceSettings()).resolves.toMatchObject({ install: null })
  })

  it('throws when the read fails or answers something else', async () => {
    api.request.mockRejectedValueOnce(new Error('offline'))
    await expect(getVoiceSettings()).rejects.toThrow('offline')
    api.request.mockResolvedValueOnce({ available: true })
    await expect(getVoiceSettings()).rejects.toThrow()
  })
})
