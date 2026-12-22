/**
 * PRD-293 US-207 and US-212 — what the read of Auto's settings (`GET /api/workspaces/current/orchestrator`) says
 * beside the values, and the reset of one setting, through apiClient.
 *
 * Beside the values the read carries `defaults` (each setting's value when nothing is stored, in the values' own
 * shape; `llm` is null when the install's default model could not be read), `stored` (the path of each setting a
 * value is stored for, such as `heartbeat.interval_minutes` or `llm.temperature`; a stored value equal to its
 * default is still stored), `reset_paths` (the settings a reset can take back to their default) and
 * `weekly_review` (when the last weekly review was filed and its address; both null before the first; the whole
 * field null when it could not be read). PRD-300: `dashboards_model` defaults to null ("Same as Auto"); once one is
 * saved, `stored` names `dashboards_model.provider` and `dashboards_model.model_id`, and a reset of either takes it
 * back to null.
 *
 * `POST /api/workspaces/current/orchestrator/reset` removes the value stored for one path, so its default applies
 * again, and answers the read. Owners and admins, as a save; a path not in `reset_paths` is refused.
 */
import { apiClient } from '@/lib/api-client'

export const AUTO_SETTINGS_PATH = '/api/workspaces/current/orchestrator'
export const AUTO_SETTING_RESET_PATH = `${AUTO_SETTINGS_PATH}/reset`

/** A setting's path in the read: a top-level field, or `heartbeat.<key>`, `harness.mode`, `llm.<key>`. */
export type AutoSettingPath = string

/** The last weekly review: when it was filed (ISO 8601) and where it opens in the app. */
export interface WeeklyReviewFacts {
  readonly last_at: string | null
  readonly href: string | null
}

/** Each setting's default, in the shape of the values. */
export interface AutoSettingsDefaults {
  readonly personality_mode: string
  readonly custom_soul: string
  readonly communication_style: string
  readonly proactive_level: string
  readonly thinking_level: string
  readonly preferred_channel: string
  readonly heartbeat: Readonly<Record<string, string | number | boolean>>
  readonly harness: Readonly<Record<string, string>>
  readonly llm: Readonly<Record<string, string | number | null>> | null
  /** PRD-300: null, "Same as Auto"; absent from a server that predates it. */
  readonly dashboards_model?: null
}

/** What the read says beside the values. */
export interface AutoSettingsFacts {
  readonly defaults: AutoSettingsDefaults
  readonly stored: readonly AutoSettingPath[]
  readonly reset_paths: readonly AutoSettingPath[]
  readonly weekly_review: WeeklyReviewFacts | null
}

/** A value is stored for `path` (it shows "Changed" when it also differs from its default). */
export function isStored(facts: Pick<AutoSettingsFacts, 'stored'>, path: AutoSettingPath): boolean {
  return facts.stored.includes(path)
}

/** Remove the value stored for `path`, so its default applies again; answers the read. */
export function resetAutoSetting<T extends AutoSettingsFacts>(path: AutoSettingPath): Promise<T> {
  return apiClient.post<T>(AUTO_SETTING_RESET_PATH, { path })
}
