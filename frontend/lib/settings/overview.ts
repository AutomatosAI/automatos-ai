/**
 * PRD-293 US-213 and US-208 — the two reads Settings' section list needs from the server, through apiClient.
 *
 * `GET /api/settings/edition`: what this install's edition offers (`editions.current()` on the server), in place
 * of edition tests in the browser. `GET /api/settings/attention`: each section the person may see that holds
 * something relied on that cannot work, with the word drawn beside its name ("No key", "Not connected"). The
 * server leaves out every section the person may not see.
 *
 * Both answers are checked where they enter the browser: an edition answer off its shape is refused whole (a
 * section list drawn from a guess would show sections the install does not have); an attention entry off its
 * shape is left out.
 */
import { apiClient } from '@/lib/api-client'

export const SETTINGS_EDITION_PATH = '/api/settings/edition'
export const SETTINGS_ATTENTION_PATH = '/api/settings/attention'

/** How a person signs in on this edition: no sign-in (local), the hosted account provider, or the organisation's. */
export type SettingsSignIn = 'none' | 'clerk' | 'oidc'

export interface SettingsEditionFacts {
  /** The edition's name, for what reports it (About); never compared to decide anything. */
  readonly edition: string
  readonly signIn: SettingsSignIn
  readonly billing: boolean
  readonly sessionMode: boolean
  /** The install calls Automatos Cloud's Sync. Whether the Sync is on is the Cloud sync status's own answer. */
  readonly cloudSync: boolean
  /** A person's profile is edited here; false where the sign-in provider owns it. */
  readonly profileEditable: boolean
  readonly multiPerson: boolean
  /** The Developer group: API keys, Webhooks, Widget (D20). */
  readonly developer: boolean
}

export interface SettingsAttention {
  /** The section's address segment (`models`, `channels`, …). */
  readonly section: string
  /** The short word drawn beside the section's name. */
  readonly word: string
  /** One sentence saying what cannot work. */
  readonly detail: string
}

export const SETTINGS_EDITION_REFUSED = 'The server’s answer about this edition could not be read.'

const SIGN_IN_KINDS: readonly SettingsSignIn[] = ['none', 'clerk', 'oidc']

function isRecordLike(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isSignIn(value: unknown): value is SettingsSignIn {
  return typeof value === 'string' && (SIGN_IN_KINDS as readonly string[]).includes(value)
}

/** The edition answer, or null when any field is missing or of the wrong kind. */
export function parseSettingsEdition(value: unknown): SettingsEditionFacts | null {
  if (!isRecordLike(value)) return null
  const { edition, sign_in: signIn } = value
  if (typeof edition !== 'string' || !isSignIn(signIn)) return null
  const flags = {
    billing: value.billing,
    sessionMode: value.session_mode,
    cloudSync: value.cloud_sync,
    profileEditable: value.profile_editable,
    multiPerson: value.multi_person,
    developer: value.developer,
  }
  if (!Object.values(flags).every((flag) => typeof flag === 'boolean')) return null
  return { edition, signIn, ...(flags as Record<keyof typeof flags, boolean>) }
}

function parseAttentionEntry(value: unknown): SettingsAttention | null {
  if (!isRecordLike(value)) return null
  const { section, word, detail } = value
  if (typeof section !== 'string' || section === '' || typeof word !== 'string' || word === '') return null
  return { section, word, detail: typeof detail === 'string' ? detail : '' }
}

/** The attention answer's entries; an entry off its shape is left out, an answer off its shape is none. */
export function parseSettingsAttention(value: unknown): readonly SettingsAttention[] {
  if (!isRecordLike(value) || !Array.isArray(value.sections)) return []
  return value.sections.flatMap((entry) => {
    const parsed = parseAttentionEntry(entry)
    return parsed === null ? [] : [parsed]
  })
}

/** What this install's edition offers; throws when the answer cannot be read. */
export async function getSettingsEdition(): Promise<SettingsEditionFacts> {
  const facts = parseSettingsEdition(await apiClient.get<unknown>(SETTINGS_EDITION_PATH))
  if (facts === null) throw new Error(SETTINGS_EDITION_REFUSED)
  return facts
}

/** The sections the person may see that need attention, each with its word. */
export async function getSettingsAttention(): Promise<readonly SettingsAttention[]> {
  return parseSettingsAttention(await apiClient.get<unknown>(SETTINGS_ATTENTION_PATH))
}
