/**
 * Orchestrator settings (PRD-55): the shapes GET/PUT /api/workspaces/current/orchestrator
 * carry, the option lists Settings > Orchestrator offers, and the pure helpers its hooks
 * use. Moved out of SystemLLMSettingsTab.tsx unchanged (PRD-263 PR-1E-a) so each part of
 * the tab fits the component length rule.
 */

import { getDefaultModelConfig } from '@/lib/llm-defaults'
import type { ModelRoute } from '@/lib/llm-defaults'

/**
 * Auto's LLM block. It has no top P or penalties (PRD-293 D18): Auto's requests use the provider's own
 * defaults for them, and the save route drops them if sent.
 */
export interface LLMConfig {
  provider: string
  model_id: string
  temperature: number
  max_tokens: number
  /** Read only: Auto's row follows the install's default model (PRD-287 US-303). A save ignores it. */
  follows_install_default?: boolean
}

/** A value an edit writes into the LLM block. */
export type LLMValue = string | number | boolean | string[] | null

/** Several LLM block keys at once (a model pick writes the pair together). */
export type LLMPatch = (patch: Record<string, LLMValue>) => void

export interface HeartbeatConfig {
  enabled: boolean
  interval_minutes: number
  active_hours_start: string
  active_hours_end: string
  timezone: string
  checklist: string
}

/** HARNESS settings (PRD-263 US-017): the mode is the only control; the one schedule is weekly. */
export interface HarnessConfig {
  schedule?: string
  mode: string
}

export interface OrchestratorConfig {
  personality_mode: string
  custom_soul: string
  communication_style: string
  proactive_level: string
  thinking_level: string
  preferred_channel: string
  llm?: LLMConfig
  heartbeat: HeartbeatConfig
  harness: HarnessConfig
}

export interface ConnectedChannel {
  key: string
  platform: string
}

export const PERSONALITY_PRESETS: Record<string, { label: string; description: string }> = {
  friendly: { label: 'Friendly', description: 'Warm, approachable, celebrates wins with you' },
  professional: { label: 'Professional', description: 'Polished, structured, enterprise-appropriate' },
  technical: { label: 'Technical', description: 'Precise, detailed, developer-focused' },
  custom: { label: 'Custom', description: 'Write your own personality prompt' },
}

export const COMMUNICATION_STYLES: Record<string, { label: string; description: string }> = {
  concise: { label: 'Concise', description: 'Short, direct answers' },
  balanced: { label: 'Balanced', description: 'Clear answers with helpful context' },
  detailed: { label: 'Detailed', description: 'Thorough explanations with examples' },
}

export const PROACTIVE_LEVELS: Record<string, { label: string; description: string }> = {
  silent: { label: 'Silent', description: 'Heartbeat runs but never notifies' },
  notify: { label: 'Notify Only', description: 'Reports findings but takes no action' },
  act_notify: { label: 'Act & Notify', description: 'Takes action and tells you what it did' },
  autonomous: { label: 'Fully Autonomous', description: 'Acts independently, reports summary' },
}

/**
 * The thinking dial (PRD-293 US-205): the levels the save route takes, Off first and the default.
 * A level reaches Auto's model only where the server sends one: the catalogue's answer says so for
 * each model (`takes_thinking_level`).
 */
export const THINKING_LEVELS: Record<string, string> = {
  off: 'Off',
  low: 'Low',
  medium: 'Medium',
  high: 'High',
}
export const DEFAULT_THINKING_LEVEL = 'off'
export const THINKING_HELP = 'How long Auto reasons before it answers. A higher level costs more per answer.'
export const THINKING_UNSUPPORTED = "This model's provider does not take a thinking level."
export const THINKING_CHECKING = 'Checking whether this model takes a thinking level.'
export const THINKING_READ_FAILED = 'Could not check whether this model takes a thinking level.'
export const THINKING_NO_MODEL = 'Choose a model first. The thinking level depends on the model.'

/**
 * Whether Auto's model takes a thinking level: `unknown` until the catalogue has answered, `failed`
 * when it could not be read, `no-model` when no model is chosen. The dial is open only on `supported`.
 */
export type ThinkingSupport = 'supported' | 'unsupported' | 'unknown' | 'failed' | 'no-model'

/**
 * The level the dial shows: the stored one when the dial is open and offers it, else Off.
 */
export function shownThinkingLevel(stored: string | null | undefined, support: ThinkingSupport): string {
  if (support !== 'supported' || !stored || !(stored in THINKING_LEVELS)) return DEFAULT_THINKING_LEVEL
  return stored
}

/**
 * The level a save sends, or undefined to send none (the stored level stays as it is). An open dial
 * sends what it shows. Off only when the catalogue has answered that the model takes no level, so a
 * stored level never switches itself on with a later model. While the answer is unknown (being read,
 * its read failed, or no model is chosen) a save leaves the stored level alone.
 */
export function savedThinkingLevel(stored: string | null | undefined, support: ThinkingSupport): string | undefined {
  if (support === 'supported') return shownThinkingLevel(stored, support)
  return support === 'unsupported' ? DEFAULT_THINKING_LEVEL : undefined
}

export const DEFAULT_HARNESS_MODE = 'report_only'

/** The HARNESS modes (PRD-263 US-017, section 8 copy); US-054 added Propose. */
export const HARNESS_MODE_OPTIONS = [
  {
    value: DEFAULT_HARNESS_MODE,
    label: 'Report only',
    description: 'HARNESS writes a weekly report on your agents and changes nothing.',
  },
  {
    value: 'propose',
    label: 'Propose',
    description:
      'each change HARNESS suggests comes to you as an Approvals card, and nothing changes until you ' +
      'approve it. Cards appear only when proposals are switched on for this installation.',
  },
  {
    value: 'disabled',
    label: 'Disabled',
    description: 'HARNESS does not run for this workspace.',
  },
] as const

export const HARNESS_HELP_TEXT =
  'HARNESS runs once a week, on a weekday, and judges only agents with enough Tasks.'

/** The option a stored mode shows as: itself when offered, else Report only. */
export function harnessModeOption(mode?: string) {
  return HARNESS_MODE_OPTIONS.find((option) => option.value === mode) ?? HARNESS_MODE_OPTIONS[0]
}

/** Auto's output budget when nothing is stored. */
const AUTO_MAX_TOKENS = 4000

/** The LLM block an edit starts from when the config has none yet. */
export const EMPTY_LLM_CONFIG: LLMConfig = { provider: '', model_id: '', temperature: 0.7, max_tokens: AUTO_MAX_TOKENS }

/** Auto's LLM block on `route` (else the cached platform default), with the default temperature and budget. */
export function autoLLMDefaults(route?: ModelRoute): LLMConfig {
  const { provider, model_id, temperature } = getDefaultModelConfig(route)
  return { provider, model_id, temperature, max_tokens: AUTO_MAX_TOKENS }
}

/** The config the tab shows when the orchestrator endpoint cannot be read. */
export function fallbackOrchestratorConfig(): OrchestratorConfig {
  return {
    personality_mode: 'friendly',
    custom_soul: '',
    communication_style: 'balanced',
    proactive_level: 'notify',
    thinking_level: DEFAULT_THINKING_LEVEL,
    preferred_channel: 'in_app',
    heartbeat: {
      enabled: false,
      interval_minutes: 30,
      active_hours_start: '08:00',
      active_hours_end: '20:00',
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
      checklist: '- Check agent health status\n- Review pending webhook failures\n- Summarize today\'s activity',
    },
    llm: autoLLMDefaults(),
    harness: {
      schedule: 'weekly',
      mode: DEFAULT_HARNESS_MODE,
    },
  }
}

/** The connected channels the notification dropdowns offer, one per platform. */
export function connectedChannelsFrom(integrations: any, channels: any): ConnectedChannel[] {
  const found: ConnectedChannel[] = []
  const seen = new Set<string>()
  const platformMap: Record<string, string> = { telegram_bot_token: 'telegram', slack_bot_token: 'slack' }
  if (integrations) {
    for (const [key, val] of Object.entries(integrations)) {
      const platform = platformMap[key]
      if (platform && (val as any)?.configured && !seen.has(platform)) {
        found.push({ key, platform })
        seen.add(platform)
      }
    }
  }
  if (Array.isArray(channels)) {
    for (const ch of channels) {
      if (!seen.has(ch.platform)) {
        found.push({ key: `channel:${ch.id}`, platform: ch.platform })
        seen.add(ch.platform)
      }
    }
  }
  return found
}
