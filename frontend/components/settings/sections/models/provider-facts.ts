/**
 * PRD-293 US-405 (PRD-287 §4.5) — the facts of one provider's card, as pure functions: its keys, which key its
 * calls go out on now, the line under its title (how many models, who pays, the key's state, why it cannot be
 * called), the line its closed card shows, whether it is one of the workspace's own providers or one to add
 * (PRD-315 1.2), and whether the workspace calls Azure on its own key.
 */
import { groupModelCount, whoPaysLabel } from '@/components/models/model-copy'
import { NO_KEY_YET, reasonInSettings } from '@/components/models/reason-words'
import { KEY_REFUSED, REASON_KEY_REFUSED } from '@/components/models/model-types'
import type { ModelReason, ProviderGroupInfo } from '@/components/models/model-types'
import type { ApiKeyOut, ProviderOption } from '@/components/settings/api-keys-types'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { OWN_SERVER_PROVIDER } from '@/components/settings/own-server/own-server-types'
import { canonicalProvider } from '@/lib/api/model-policy'
import {
  ADDRESS_SAVED, ADDRESS_SAVED_NOT_USED, KEY_SAVED, KEY_SAVED_NOT_USED, KEY_STATE_WORDS, NO_KEY_STATE, USING_WORDS,
} from './copy'

export const AZURE_PROVIDER = 'azure'
const OWN_KEY = 'own_key'
/** The install would serve the provider and the workspace has no credits left: theirs, and stopped. */
const NO_CREDITS = 'no_credits'
/** The server's codes for a provider with no key in use. */
const NO_KEY_CODES: ReadonlySet<string> = new Set(['no_key', 'own_key_only'])

/** One provider's card: the provider, its saved keys, the catalogue's facts and its switches. */
export interface ProviderView {
  readonly provider: ProviderOption
  readonly keys: readonly ApiKeyOut[]
  /** The catalogue's facts for it; null under the install lock or before the catalogue answers. */
  readonly group: ProviderGroupInfo | null
  /** "Use my key" is on. */
  readonly ownKeyOn: boolean
  /** The install holds a key for it. */
  readonly hasInstallKey: boolean
}

/** This provider's keys, under any of its names. */
export function keysOf(keys: readonly ApiKeyOut[], provider: string): ApiKeyOut[] {
  return keys.filter((key) => canonicalProvider(key.provider) === canonicalProvider(provider))
}

export function groupFor(groups: readonly ProviderGroupInfo[] | null, provider: string): ProviderGroupInfo | null {
  return groups?.find((group) => canonicalProvider(group.provider) === canonicalProvider(provider)) ?? null
}

/** The install lock is on this provider: its calls run on the install's own credentials. */
function managedByPolicy(provider: string, lockedProvider: string | null): boolean {
  return Boolean(lockedProvider && canonicalProvider(provider) === canonicalProvider(lockedProvider))
}

/** Which key the provider's calls go out on now; only a key that passed its check can be the one in use. */
export function usingWords(view: ProviderView, lockedProvider: string | null): string {
  if (managedByPolicy(view.provider.value, lockedProvider)) {
    return view.provider.value === OWN_SERVER_PROVIDER ? USING_WORDS.managedOwnServer : USING_WORDS.managed
  }
  if (view.ownKeyOn && view.keys.some((key) => key.is_active)) return USING_WORDS.own
  return view.hasInstallKey ? USING_WORDS.install : USING_WORDS.none
}

function facts(group: ProviderGroupInfo): readonly string[] {
  const pays = group.callable ? whoPaysLabel(group.who_pays) : null
  const state = group.key_state ? KEY_STATE_WORDS[group.key_state] ?? null : null
  return [groupModelCount(group.model_count), pays, state].filter((fact): fact is string => fact !== null)
}

/** "2 models · Your key · Key works", from the catalogue's facts; null without them. */
export function factsLine(group: ProviderGroupInfo | null): string | null {
  return group ? facts(group).join(' · ') : null
}

/** One of them is a key, and not only an address (masked as empty). */
function hasRealKey(keys: readonly ApiKeyOut[]): boolean {
  return keys.some((key) => key.masked_key !== '')
}

/** What is saved for a provider with no key in use: a key, an address with no key (masked as empty), or nothing. */
function savedWords({ keys }: ProviderView): string {
  if (keys.length === 0) return NO_KEY_YET
  return hasRealKey(keys) ? KEY_SAVED_NOT_USED : ADDRESS_SAVED_NOT_USED
}

/** The same before the model list has said whether it is in use. */
function onlySavedWords({ keys }: ProviderView): string {
  if (keys.length === 0) return NO_KEY_YET
  return hasRealKey(keys) ? KEY_SAVED : ADDRESS_SAVED
}

/** Why the provider cannot be called now, or null when it can. */
function reasonOf(group: ProviderGroupInfo | null): ModelReason | null {
  return group && !group.callable ? group.reason ?? null : null
}

/**
 * Why the provider cannot be called now, as Settings says it (PRD-315 1.6); null when it can. A saved key that is
 * switched off or failed its check is not "no key yet".
 */
export function notCallableReason(view: ProviderView, keysKeptToInstall: boolean): string | null {
  const reason = reasonOf(view.group)
  if (!reason) return null
  if (view.keys.length > 0 && NO_KEY_CODES.has(reason.code) && !keysKeptToInstall) return savedWords(view)
  return reasonInSettings(reason, keysKeptToInstall)
}

/** The same in a few words, for the closed card. */
function shortReason(view: ProviderView, reason: ModelReason): string {
  if (NO_KEY_CODES.has(reason.code)) return savedWords(view)
  return reason.code === REASON_KEY_REFUSED ? KEY_STATE_WORDS.refused : reason.message
}

/** A provider's closed card. `problem`: something is wrong with it, and the line says what. */
export interface ClosedLine {
  readonly text: string
  readonly problem: boolean
}

/**
 * Without the catalogue's facts: which key its calls go out on. Under the install's lock that is known; while the
 * catalogue is read, or could not be, a saved key is only said to be saved.
 */
function lineWithoutFacts(view: ProviderView, lockedProvider: string | null): ClosedLine {
  const using = usingWords(view, lockedProvider)
  if (using !== USING_WORDS.none) return { text: using, problem: false }
  return { text: lockedProvider === null ? onlySavedWords(view) : savedWords(view), problem: false }
}

/** "16 models · Your key · Key works", or "16 models · Key refused" (PRD-315 1.1). */
export function closedLine(view: ProviderView, lockedProvider: string | null): ClosedLine {
  const { group } = view
  if (!group) return lineWithoutFacts(view, lockedProvider)
  const reason = reasonOf(group)
  const why = reason ? shortReason(view, reason) : null
  // A refused key is both the key's state and the reason: said once.
  const said = Array.from(new Set([...facts(group), ...(why ? [why] : [])]))
  return { text: said.join(' · '), problem: group.key_state === KEY_REFUSED || (why !== null && why !== NO_KEY_YET) }
}

/**
 * One of the workspace's own providers, not one to add: it can be called now, or it is theirs and stopped (a saved
 * key that is refused or not in use, no credits left), so the fault shows at the top and not under Add a provider.
 */
export function isYours(view: ProviderView, lockedProvider: string | null): boolean {
  const { group } = view
  if (view.keys.length > 0 || managedByPolicy(view.provider.value, lockedProvider)) return true
  if (!group) return lockedProvider === null && view.hasInstallKey
  return group.callable || group.reason?.code === NO_CREDITS
}

/** The saved key's state in words, for the key check row. */
export function keyStateWords(group: ProviderGroupInfo | null, keys: readonly ApiKeyOut[]): string {
  if (keys.length === 0) return NO_KEY_STATE
  const state = group?.key_state ? KEY_STATE_WORDS[group.key_state] : undefined
  return state ?? KEY_STATE_WORDS.not_checked
}

/** Provider → label, from the catalogue's providers block and the answer's own labels. */
export function providerLabelsOf(answer: ModelsSummaryAnswer | null): Record<string, string> {
  const fromGroups = Object.fromEntries((answer?.provider_groups ?? []).map((group) => [group.provider, group.label]))
  return { ...(answer?.provider_labels ?? {}), ...fromGroups }
}

/** The workspace calls Azure on its own key now ("use my key" on, a key that works). */
export function onOwnAzureKey(group: ProviderGroupInfo | null): boolean {
  return Boolean(group?.callable && group.who_pays === OWN_KEY)
}
