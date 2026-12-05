/**
 * PRD-293 US-207 — one of Auto's settings is reset at `POST /api/workspaces/current/orchestrator/reset` through
 * apiClient, naming its path, and the answer (the read) is handed back as it came; a path is stored when the read's
 * `stored` names it.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const post = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { post } }))

import { AUTO_SETTING_RESET_PATH, isStored, resetAutoSetting, type AutoSettingsFacts } from '../auto-settings'

const READ: AutoSettingsFacts = {
  defaults: {
    personality_mode: 'friendly', custom_soul: '', communication_style: 'balanced', proactive_level: 'notify',
    thinking_level: 'off', preferred_channel: 'in_app',
    heartbeat: { enabled: false, interval_minutes: 30 },
    harness: { schedule: 'weekly', mode: 'report_only' },
    llm: { provider: 'anthropic', model_id: 'claude-haiku-5-5', temperature: 0.7 },
  },
  stored: ['heartbeat.enabled'],
  reset_paths: ['heartbeat.interval_minutes', 'llm.temperature'],
  weekly_review: { last_at: null, href: null },
}

afterEach(() => post.mockReset())

describe('resetAutoSetting', () => {
  it('posts the path and answers the read', async () => {
    post.mockResolvedValue(READ)

    await expect(resetAutoSetting('heartbeat.interval_minutes')).resolves.toEqual(READ)

    expect(AUTO_SETTING_RESET_PATH).toBe('/api/workspaces/current/orchestrator/reset')
    expect(post).toHaveBeenCalledWith('/api/workspaces/current/orchestrator/reset', { path: 'heartbeat.interval_minutes' })
  })

  it('passes a refusal on', async () => {
    post.mockRejectedValue(new Error('This setting has no default to go back to.'))

    await expect(resetAutoSetting('personality_mode')).rejects.toThrow('no default')
  })
})

describe('isStored', () => {
  it('is true only for a path the read names as stored', () => {
    expect(isStored(READ, 'heartbeat.enabled')).toBe(true)
    expect(isStored(READ, 'heartbeat.interval_minutes')).toBe(false)
  })
})
