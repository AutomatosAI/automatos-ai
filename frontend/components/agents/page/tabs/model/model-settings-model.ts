/**
 * PRD-291 §4.4 — the five settings an API agent's model answers with, moved from the Configure popup's
 * Model tab with their ranges, their defaults and their help ids. Pure.
 *
 * A stored 0 is shown as 0: the popup read `value || default`, which showed a temperature of 0 as 0.7.
 */
import type { AgentModelConfig } from '../../draft/settings-draft'

export type ModelSettingKey = 'temperature' | 'max_tokens' | 'top_p' | 'frequency_penalty' | 'presence_penalty'

export interface ModelSetting {
  readonly key: ModelSettingKey
  readonly label: string
  /** The `InlineHelp` id the popup used. */
  readonly helpId: string
  readonly min: number
  readonly max: number
  readonly step: number
  /** What the popup showed when nothing is stored. */
  readonly fallback: number
  /** Decimals shown; 0 for a whole number. */
  readonly digits: number
  readonly hint?: string
  /** Under the "Advanced" heading. */
  readonly advanced: boolean
}

export const MODEL_SETTINGS: readonly ModelSetting[] = [
  {
    key: 'temperature', label: 'Temperature', helpId: 'agents.config.model.temperature',
    min: 0, max: 2, step: 0.1, fallback: 0.7, digits: 2, advanced: false,
    hint: 'Controls randomness. Lower = more focused, Higher = more creative',
  },
  {
    key: 'max_tokens', label: 'Max output tokens', helpId: 'agents.config.model.max_tokens',
    min: 100, max: 16384, step: 100, fallback: 2000, digits: 0, advanced: false,
    hint: "Maximum tokens in the model's response",
  },
  {
    key: 'top_p', label: 'Top P (nucleus sampling)', helpId: 'agents.config.model.top_p',
    min: 0, max: 1, step: 0.05, fallback: 1, digits: 2, advanced: true,
  },
  {
    key: 'frequency_penalty', label: 'Frequency penalty', helpId: 'agents.config.model.frequency_penalty',
    min: 0, max: 2, step: 0.1, fallback: 0, digits: 2, advanced: true,
  },
  {
    key: 'presence_penalty', label: 'Presence penalty', helpId: 'agents.config.model.presence_penalty',
    min: 0, max: 2, step: 0.1, fallback: 0, digits: 2, advanced: true,
  },
]

/** The setting's stored value, or what the popup showed when none is stored. */
export function settingValue(config: AgentModelConfig, setting: ModelSetting): number {
  const stored = config[setting.key]
  return typeof stored === 'number' && Number.isFinite(stored) ? stored : setting.fallback
}

/** The value as the tab writes it beside the slider. */
export function formatSetting(value: number, setting: ModelSetting): string {
  return value.toFixed(setting.digits)
}
