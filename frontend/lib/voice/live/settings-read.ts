/**
 * Settings → Voice in one read (PRD-293 §4.9, US-211): `GET /api/voice/live-status`.
 *
 * Everyone who may open the Voice section gets both switches: the install's (`platform_enabled`, one true
 * or false, so the workspace's switch is drawn locked while the install has Auto Live off) and the
 * workspace's own (`workspace_enabled`). Only the operator's answer carries `install`, the "For the whole
 * install" card: for each of the provider's secrets set or not set, when and by whom (never a value), and
 * the agent id's value. Anyone else gets `install: null`.
 *
 * The read throws when it fails or answers something else, so a section can show its failed state; it is
 * never drawn from defaults.
 */
import { apiClient } from '@/lib/api-client'
import { LIVE_STATUS_PATH } from '@/lib/voice/host/availability'

const VOICE_READ_MALFORMED = "Settings → Voice could not read the install's answer."

/** When a person last set a value, and their name; both null when nobody did. */
export interface VoiceSetBy {
  readonly set_at: string | null
  readonly set_by_name: string | null
}

/** One of the provider's secrets: whether it is set, never its value. */
export interface VoiceSecretFact extends VoiceSetBy {
  readonly is_set: boolean
}

/** The provider's agent id: not a secret, so its value is shown. */
export interface VoiceAgentIdFact extends VoiceSecretFact {
  readonly value: string | null
}

/** The operator's "For the whole install" card. */
export interface VoiceInstallCard {
  /** The provider's API key, signing key and agent id are all present. */
  readonly armed: boolean
  readonly live_enabled: VoiceSetBy & { readonly on: boolean }
  readonly retell_api_key: VoiceSecretFact
  readonly retell_webhook_secret: VoiceSecretFact
  readonly retell_agent_id: VoiceAgentIdFact
}

export interface VoiceSettingsRead {
  /** Whether a live call could start now, and the first gate that would refuse it (a code). */
  readonly available: boolean
  readonly reason: string | null
  /** The install's switch. */
  readonly platform_enabled: boolean
  /** The workspace's own switch. */
  readonly workspace_enabled: boolean
  readonly retell_voice_id: string | null
  readonly used_minutes: number
  readonly cap_minutes: number
  readonly active_calls: number
  readonly max_call_minutes: number
  /** The caller is the operator. */
  readonly viewer_is_admin: boolean
  /** The operator's install card; null for anyone else. */
  readonly install: VoiceInstallCard | null
}

/** Settings → Voice's read; throws when it fails or the answer is not the Voice read's. */
export async function getVoiceSettings(): Promise<VoiceSettingsRead> {
  const answer = await apiClient.request<VoiceSettingsRead>(LIVE_STATUS_PATH)
  if (typeof answer?.platform_enabled !== 'boolean' || typeof answer?.workspace_enabled !== 'boolean') {
    throw new Error(VOICE_READ_MALFORMED)
  }
  return Object.freeze({ ...answer, install: answer.install ?? null })
}
