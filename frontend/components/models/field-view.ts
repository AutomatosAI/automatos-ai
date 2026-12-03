/**
 * PRD-287 §4.4 — what the closed field says, from the page's props and the catalogue's answer:
 * the model's name, the provider serving it when that is not its maker, who pays, and its state.
 *
 * - cannot run: the server's reason (no key, no credits, outside the lock or the limit…, an open
 *   set of codes, each with its sentence; outside the owner's limit is named first, "Outside the
 *   limit.", then the server's sentence); a key the provider refused; a model no longer listed;
 * - running through another provider (R6): the page names the provider serving it by fallback;
 * - following the install's default (Auto), and set by the install: from the page.
 */
import {
  CHECKING_MODEL, CHOOSE_A_MODEL, COULD_NOT_CHECK, OUTSIDE_LIMIT, OUTSIDE_LOCK, RETIRED, keyRefused, runningThrough,
  servedBy, whoPaysLabel,
} from './model-copy'
import { servedByAnother } from './model-facts'
import { KEY_REFUSED, REASON_OUTSIDE_LIMIT } from './model-types'
import type { CatalogModel, ModelReason, ModelValue, ProviderGroupInfo } from './model-types'
import type { CurrentModel } from './use-current-model'

export type FieldTone = 'muted' | 'problem'

export interface FieldView {
  /** The model's name, or its id while it is not found; null when nothing is chosen. */
  name: string | null
  /** The provider serving the model when it is not its maker. */
  servedBy: string | null
  whoPays: string | null
  /** The line under the field, and how it reads. */
  status: { text: string; tone: FieldTone } | null
  /** Why the model cannot run, for the popup's band; null when it can. */
  problem: string | null
}

export interface FieldFacts {
  value: ModelValue
  lookup: CurrentModel
  /** The label of the provider serving the model by fallback (R6), from the page. */
  runningThroughLabel?: string | null
}

function refusedKey(model: CatalogModel, group: ProviderGroupInfo | null): boolean {
  return group?.key_state === KEY_REFUSED && model.who_pays === 'own_key'
}

/** The server's reason in words; outside the owner's limit is named before the server's sentence. */
function reasonText(reason: ModelReason): string {
  return reason.code === REASON_OUTSIDE_LIMIT ? `${OUTSIDE_LIMIT}. ${reason.message}` : reason.message
}

/** Why the stored model cannot run now, or null. */
export function problemOf(lookup: CurrentModel): string | null {
  if (lookup.status === 'missing') return lookup.locked ? OUTSIDE_LOCK : RETIRED
  if (lookup.status !== 'found') return null
  if (lookup.model.not_choosable_reason) return reasonText(lookup.model.not_choosable_reason)
  return refusedKey(lookup.model, lookup.group) ? keyRefused(lookup.group?.label ?? lookup.model.serving_provider_label) : null
}

function statusOf(lookup: CurrentModel, problem: string | null, through: string | null): FieldView['status'] {
  if (through) return { text: [runningThrough(through), problem].filter(Boolean).join(' '), tone: 'muted' }
  if (problem) return { text: problem, tone: 'problem' }
  if (lookup.status === 'loading') return { text: CHECKING_MODEL, tone: 'muted' }
  if (lookup.status === 'failed') return { text: COULD_NOT_CHECK, tone: 'muted' }
  return null
}

export function fieldView({ value, lookup, runningThroughLabel = null }: FieldFacts): FieldView {
  const found = lookup.status === 'found' ? lookup.model : null
  const problem = problemOf(lookup)
  return {
    name: found?.display_name ?? (value.model_id || null),
    servedBy: found && servedByAnother(found) ? found.serving_provider_label : null,
    whoPays: found ? whoPaysLabel(found.who_pays) : null,
    status: statusOf(lookup, problem, runningThroughLabel),
    problem,
  }
}

/** The field button's name: what it is for, the model, the provider serving it and who pays. */
export function fieldLabel(label: string, view: FieldView): string {
  const parts = [view.name ?? CHOOSE_A_MODEL, view.servedBy ? servedBy(view.servedBy) : null, view.whoPays]
  return `${label}: ${parts.filter(Boolean).join(', ')}`
}
