/**
 * PRD-293 US-405, US-111 — the install's model rows (`/api/system-settings`, categories `orchestrator_llm`,
 * `system_llm`, `embeddings`), as pure functions: which rows each card draws, where a row's value comes from,
 * the choices a row offers and the rows a reset would change.
 *
 * A row's facts (its source, its lock, its label and help, when and by whom it was set) come from the settings
 * register through the route. A row the route marks as advanced (the credential names, the RAG priors) is drawn
 * by the Advanced card, not here.
 */
import { OWN_SERVER_LABEL, OWN_SERVER_PROVIDER } from '@/components/settings/own-server/own-server-types'
import type { ValueSource } from '@/components/settings/parts/parts-copy'
import type { SystemSetting } from '@/lib/api/system-settings'

const ORCHESTRATOR_CATEGORY = 'orchestrator_llm'
const SYSTEM_CATEGORY = 'system_llm'
const EMBEDDINGS_CATEGORY = 'embeddings'
export const MODEL_CATEGORIES = [ORCHESTRATOR_CATEGORY, SYSTEM_CATEGORY, EMBEDDINGS_CATEGORY] as const
export type ModelCategory = (typeof MODEL_CATEGORIES)[number]
export type TierCategory = typeof ORCHESTRATOR_CATEGORY | typeof SYSTEM_CATEGORY

export const PROVIDER_KEY = 'provider'
export const MODEL_KEY = 'model'
export const TEMPERATURE_KEY = 'temperature'
export const DIMENSIONS_KEY = 'dimensions'
export const RERANK_ENABLED_KEY = 'rerank_enabled'
export const RERANK_MODEL_KEY = 'rerank_model'

/** The rows each card draws, in order; the tiers' provider and model are one model field. */
export const TIER_VALUE_KEYS: readonly string[] = [TEMPERATURE_KEY, 'max_tokens']
export const EMBEDDING_KEYS: readonly string[] = [PROVIDER_KEY, MODEL_KEY, DIMENSIONS_KEY, 'chunk_size', 'cache_dir']

const ON_TEXT = 'true'
const OFF_TEXT = 'false'
const SERVER_SOURCES: Readonly<Record<string, ValueSource>> = { here: 'set_here', environment: 'environment', default: 'default' }
const NUMBER_TYPES: ReadonlySet<string> = new Set(['int', 'integer', 'float', 'number'])

/** The row with this key, or undefined when it has not been seeded. */
export function rowOf(rows: readonly SystemSetting[], key: string): SystemSetting | undefined {
  return rows.find((row) => row.key === key)
}

/**
 * Where a row's value comes from, as the route says it (`here` is "Set here"). A server from before the source
 * says nothing: then a value that differs from the default reads as set here.
 */
export function valueSourceOf(row: SystemSetting): ValueSource {
  if (row.source) return SERVER_SOURCES[row.source] ?? 'default'
  return (row.value ?? '') !== (row.default_value ?? '') && row.value !== null ? 'set_here' : 'default'
}

/** The environment holds the row: it cannot be changed or reset here. */
export function lockedByEnvironment(row: SystemSetting): boolean {
  return row.locked === true || valueSourceOf(row) === 'environment'
}

/** The row's name: the register's label, else its key. */
export function rowLabel(row: SystemSetting): string {
  return row.label ?? row.key
}

/** The value a row holds now, or its default. */
export function storedValue(row: SystemSetting): string {
  return row.value ?? row.default_value ?? ''
}

/** The choices a row offers, with the stored value kept even when the list no longer has it. */
export function choicesOf(row: SystemSetting): readonly string[] | null {
  const options = row.validation_rules?.options
  if (!Array.isArray(options)) return null
  const listed = options.filter((option): option is string => typeof option === 'string')
  const stored = storedValue(row)
  return stored && !listed.includes(stored) ? [stored, ...listed] : listed
}

/** A choice's words: the slug as stored, except `own_server`, which reads "Your own model server". */
export function choiceLabel(choice: string): string {
  return choice === OWN_SERVER_PROVIDER ? OWN_SERVER_LABEL : choice
}

export function isNumberRow(row: SystemSetting): boolean {
  return NUMBER_TYPES.has(row.value_type)
}

export function isOn(row: SystemSetting | undefined): boolean {
  return row ? storedValue(row).trim().toLowerCase() === ON_TEXT : false
}

export function storedSwitch(on: boolean): string {
  return on ? ON_TEXT : OFF_TEXT
}

/**
 * The rows a reset would change: each one with a default, not a secret, not held by the environment, whose value
 * differs from its default.
 */
export function rowsReset(rows: readonly SystemSetting[]): readonly SystemSetting[] {
  return rows.filter((row) => !row.is_sensitive && !lockedByEnvironment(row) && row.default_value !== null
    && (row.value ?? row.default_value) !== row.default_value)
}
