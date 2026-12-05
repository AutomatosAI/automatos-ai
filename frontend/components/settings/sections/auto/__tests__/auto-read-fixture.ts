/**
 * PRD-293 US-404 — the read of Auto's settings the tests start from, with no component behind it: temperature and
 * the heartbeat switch are stored and differ from their defaults; the communication style is stored at its default;
 * the output limit is not stored.
 */
import type { AutoRead } from '../auto-values'

export const MODEL = 'openai/gpt-6'
export const PROVIDER = 'openrouter'

const HEARTBEAT = {
  enabled: false, interval_minutes: 30, active_hours_start: '08:00', active_hours_end: '20:00', timezone: 'UTC',
  checklist: '- Check agent health status',
}

const HARNESS = { schedule: 'weekly', mode: 'report_only' }

export function autoRead(overrides: Partial<AutoRead> = {}): AutoRead {
  return {
    personality_mode: 'friendly', custom_soul: '', communication_style: 'balanced', proactive_level: 'notify',
    thinking_level: 'off', preferred_channel: 'in_app',
    llm: { provider: PROVIDER, model_id: MODEL, temperature: 0.4, max_tokens: 4000, follows_install_default: false },
    heartbeat: { ...HEARTBEAT, enabled: true },
    harness: HARNESS,
    defaults: {
      personality_mode: 'friendly', custom_soul: '', communication_style: 'balanced', proactive_level: 'notify',
      thinking_level: 'off', preferred_channel: 'in_app', heartbeat: HEARTBEAT, harness: HARNESS,
      llm: { provider: 'anthropic', model_id: 'claude-sonnet-5-5', temperature: 0.7, max_tokens: 4000 },
    },
    stored: ['llm.temperature', 'heartbeat.enabled', 'communication_style'],
    reset_paths: [
      'communication_style', 'proactive_level', 'thinking_level', 'preferred_channel', 'heartbeat.enabled',
      'heartbeat.interval_minutes', 'heartbeat.active_hours_start', 'heartbeat.active_hours_end', 'heartbeat.timezone',
      'heartbeat.checklist', 'harness.mode', 'llm.provider', 'llm.model_id', 'llm.temperature',
    ],
    weekly_review: { last_at: '2026-11-30T09:00:00Z', href: '/deliverables?deliverable=r-1' },
    ...overrides,
  }
}
