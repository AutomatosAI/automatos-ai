/**
 * PRD-287 D7 — a model's facts, worded: what it accepts, what it can do, its size and its price.
 * Facts only: no rating, no "recommended for", no calculator. A fact the catalogue does not hold
 * reads "Not published" or "Not known", never a guess.
 */
import {
  CAN_OPTIONS, FREE, NOT_KNOWN, NOT_PUBLISHED, NOTHING_LISTED,
} from './model-copy'
import type { CatalogModel } from './model-types'

const THOUSAND = 1000
const MILLION = 1_000_000
const PRICE_DECIMALS = 2

/** True when the provider serving the model is not its maker (OpenRouter serving Anthropic's). */
export function servedByAnother(model: CatalogModel): boolean {
  return Boolean(model.serving_provider) && model.provider !== model.serving_provider
}

export function tokenCount(count: number): string {
  if (count >= MILLION) return `${Number((count / MILLION).toFixed(1))}M`
  if (count >= THOUSAND) return `${Math.round(count / THOUSAND)}K`
  return String(count)
}

/** How much it reads and writes, in tokens. */
export function sizeText(model: CatalogModel): string {
  if (model.context_window <= 0) return NOT_PUBLISHED
  const reads = `${tokenCount(model.context_window)} tokens in`
  return model.max_output_tokens > 0 ? `${reads}, ${tokenCount(model.max_output_tokens)} out` : reads
}

function perMillion(costPer1k: number): string {
  return `$${Number((costPer1k * THOUSAND).toFixed(PRICE_DECIMALS))}`
}

/** The price per million tokens in and out; "Free", or "Not published" when no price is known. */
export function priceText(model: CatalogModel): string {
  if (model.is_free) return FREE
  if (!model.price_known) return NOT_PUBLISHED
  return `${perMillion(model.input_cost_per_1k)} in, ${perMillion(model.output_cost_per_1k)} out, per million tokens`
}

/** The row's one-line facts: size and price, short. */
export function shortFacts(model: CatalogModel): string {
  const size = model.context_window > 0 ? `${tokenCount(model.context_window)} tokens` : null
  const price = model.is_free ? FREE : model.price_known ? `${perMillion(model.input_cost_per_1k)} per million in` : null
  return [size, price].filter((part): part is string => part !== null).join(' · ')
}

export function acceptsText(model: CatalogModel): string {
  const modalities = model.input_modalities
  if (!modalities) return NOT_KNOWN
  return modalities.length > 0 ? modalities.join(', ') : NOTHING_LISTED
}

function yesNo(value: boolean | null | undefined): string {
  if (value === null || value === undefined) return NOT_KNOWN
  return value ? 'Yes' : 'No'
}

/** Each ability with "Yes", "No" or "Not known", in the order the filters list them. */
export function abilityFacts(model: CatalogModel): ReadonlyArray<readonly [string, string]> {
  const values: Record<string, boolean | null | undefined> = {
    tools: model.supports_functions,
    vision: model.supports_vision,
    json: model.supports_json_mode,
    reasoning: model.supports_reasoning,
  }
  return CAN_OPTIONS.map(([ability, label]) => [label, yesNo(values[ability])] as const)
}
