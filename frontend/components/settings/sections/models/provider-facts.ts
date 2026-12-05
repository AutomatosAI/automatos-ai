/**
 * PRD-293 US-405 (PRD-287 §4.5) — the facts of one provider's card, as pure functions: its keys, which key its
 * calls go out on now, the line under its title (how many models, who pays, the key's state, why it cannot be
 * called) and whether the workspace calls Azure on its own key.
 */
import { groupModelCount, whoPaysLabel } from '@/components/models/model-copy'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import type { ApiKeyOut, ProviderOption } from '@/components/settings/api-keys-types'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { OWN_SERVER_PROVIDER } from '@/components/settings/own-server/own-server-types'
import { canonicalProvider } from '@/lib/api/model-policy'
import { KEY_STATE_WORDS, NO_KEY_STATE, USING_WORDS } from './copy'

export const AZURE_PROVIDER = 'azure'
const OWN_KEY = 'own_key'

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

/** "2 models · Your key · Key works", from the catalogue's facts; null without them. */
export function factsLine(group: ProviderGroupInfo | null): string | null {
  if (!group) return null
  const pays = group.callable ? whoPaysLabel(group.who_pays) : null
  const state = group.key_state ? KEY_STATE_WORDS[group.key_state] ?? null : null
  return [groupModelCount(group.model_count), pays, state].filter(Boolean).join(' · ')
}

/** Why the provider cannot be called now, in the server's words; null when it can. */
export function notCallableReason(group: ProviderGroupInfo | null): string | null {
  return group && !group.callable && group.reason ? group.reason.message : null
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
