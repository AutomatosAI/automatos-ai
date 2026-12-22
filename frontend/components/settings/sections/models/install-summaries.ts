/**
 * PRD-315 1.1, D1 — the one line each of the install's cards shows while it is closed, and the group's own, as pure
 * functions of what the cards hold now (a typed value not saved yet included: the card then says "Unsaved" too).
 */
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import { ON, OFF } from '@/components/settings/parts/parts-copy'
import { providersForPlatformKeys } from '@/hooks/use-provider-registry'
import type { ProviderRegistry, ProviderSpec } from '@/hooks/use-provider-registry'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  COHERE_KEY_FAILED, COHERE_KEY_NOT_SET, COHERE_KEY_SET, INSTALL_KEYS_FAILED, INSTALL_LOADING, INSTALL_ROWS_FAILED,
  INSTALL_ROW_MISSING, autoStartsOn, installKeysLine, keysSetLine, temperatureLine, vectorSizeLine,
} from './copy'
import {
  DIMENSIONS_KEY, MODEL_KEY, PROVIDER_KEY, RERANK_ENABLED_KEY, RERANK_MODEL_KEY, TEMPERATURE_KEY, choiceLabel, isOn, rowOf,
  storedValue,
} from './install-rows'
import type { ModelCategory } from './install-rows'
import type { InstallRowsRead } from './use-install-models'
import { COHERE_PROVIDER } from './use-install-key-writes'

type ValueOf = (row: SystemSetting) => string
type InstallKeys = PlatformKeyStatus['platform_keys']

const SEPARATOR = ' · '

function joined(parts: readonly (string | null)[]): string {
  return parts.filter(Boolean).join(SEPARATOR)
}

function valueIn(rows: readonly SystemSetting[], key: string, valueOf: ValueOf): string | null {
  const row = rowOf(rows, key)
  return row ? valueOf(row).trim() || null : null
}

/** "openrouter · vendor/model · Temperature 0.7"; embeddings say the vector size instead. */
export function tierSummary(category: ModelCategory, rows: readonly SystemSetting[], valueOf: ValueOf): string {
  if (rows.length === 0) return INSTALL_ROW_MISSING
  const provider = valueIn(rows, PROVIDER_KEY, valueOf)
  const size = category === 'embeddings' ? valueIn(rows, DIMENSIONS_KEY, valueOf) : null
  const temperature = category === 'embeddings' ? null : valueIn(rows, TEMPERATURE_KEY, valueOf)
  return joined([
    provider ? choiceLabel(provider) : null, valueIn(rows, MODEL_KEY, valueOf),
    size ? vectorSizeLine(size) : null, temperature ? temperatureLine(temperature) : null,
  ])
}

function holdsKey(keys: InstallKeys, provider: string): boolean {
  return keys[provider]?.configured === true
}

export interface RerankFacts {
  readonly rows: readonly SystemSetting[]
  readonly valueOf: ValueOf
  readonly installKeys: InstallKeys
  readonly installKeysFailed: boolean
}

/** "On · rerank-model · Cohere key set". */
export function rerankSummary({ rows, valueOf, installKeys, installKeysFailed }: RerankFacts): string {
  const enabled = rowOf(rows, RERANK_ENABLED_KEY)
  const key = holdsKey(installKeys, COHERE_PROVIDER) ? COHERE_KEY_SET : COHERE_KEY_NOT_SET
  return joined([
    enabled ? (isOn(enabled) ? ON : OFF) : null, valueIn(rows, RERANK_MODEL_KEY, valueOf),
    installKeysFailed ? COHERE_KEY_FAILED : key,
  ])
}

/** The providers the install's keys card draws: Cohere's key is under Reranking, where it is used. */
export function installKeyProviders(registry: ProviderRegistry): readonly ProviderSpec[] {
  return providersForPlatformKeys(registry).filter((spec) => spec.slug !== COHERE_PROVIDER)
}

function countOf(registry: ProviderRegistry, installKeys: InstallKeys): { readonly set: number; readonly all: number } {
  const providers = installKeyProviders(registry)
  return { set: providers.filter((spec) => holdsKey(installKeys, spec.slug)).length, all: providers.length }
}

/** "3 of 10 set". */
export function installKeysSummary(registry: ProviderRegistry, installKeys: InstallKeys, failed: boolean): string {
  const { set, all } = countOf(registry, installKeys)
  return failed ? INSTALL_KEYS_FAILED : keysSetLine(set, all)
}

export interface InstallFacts {
  readonly rows: InstallRowsRead
  readonly registry: ProviderRegistry
  readonly installKeys: InstallKeys
  readonly installKeysFailed: boolean
}

/** The group's line: "Auto starts on vendor/model · 3 of 10 provider keys set", or what did not load. */
export function installSummary({ rows, registry, installKeys, installKeysFailed }: InstallFacts): string {
  if (rows.state === 'loading') return INSTALL_LOADING
  if (rows.state === 'failed') return INSTALL_ROWS_FAILED
  const model = valueIn(rows.rows.orchestrator_llm, MODEL_KEY, storedValue)
  const { set, all } = countOf(registry, installKeys)
  return joined([model ? autoStartsOn(model) : null, installKeysFailed ? INSTALL_KEYS_FAILED : installKeysLine(set, all)])
}
