/**
 * PRD-287 §4.4 — what the closed field says, from the page's props and the catalogue's answer:
 * the model's name, the provider serving it when that is not its maker, who pays, and its state.
 *
 * - cannot run: the server's reason (no key, no credits, outside the lock or the limit…, an open
 *   set of codes, each with its sentence). A state with a name is named first, then the sentence:
 *   "Outside the limit." (`outside_limit`), "Key refused." (`key_refused`, or the provider group's
 *   key refused while the model runs on the workspace's own key), "Retired." (a model the catalogue
 *   no longer lists, unless the install lock leaves it out);
 * - running through another provider (R6): the catalogue's `served_by` names the provider serving it
 *   by fallback, "Running through OpenRouter (no OpenAI key)."; when only its own provider bars it, the
 *   model runs, so no problem is shown;
 * - following the install's default (Auto), and set by the install: from the page.
 */
import {
  CHECKING_MODEL, CHOOSE_A_MODEL, COULD_NOT_CHECK, KEY_REFUSED_STATE, OUTSIDE_LIMIT, OUTSIDE_LOCK, RETIRED, RETIRED_STATE,
  keyRefused, runningThrough, servedBy, whoPaysLabel,
} from './model-copy'
import { servedByAnother } from './model-facts'
import { KEY_REFUSED, REASON_KEY_REFUSED, REASON_OUTSIDE_LIMIT } from './model-types'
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
}

/** The names of the states the server sends a reason for; the server's sentence follows the name. */
const STATE_NAMES: Readonly<Record<string, string>> = {
  [REASON_OUTSIDE_LIMIT]: OUTSIDE_LIMIT,
  [REASON_KEY_REFUSED]: KEY_REFUSED_STATE,
}

function named(state: string, sentence: string): string {
  return `${state}. ${sentence}`
}

function refusedKey(model: CatalogModel, group: ProviderGroupInfo | null): boolean {
  return group?.key_state === KEY_REFUSED && model.who_pays === 'own_key'
}

/** The server's reason in words; a state with a name is named before the server's sentence. */
function reasonText(reason: ModelReason): string {
  const state = STATE_NAMES[reason.code]
  return state ? named(state, reason.message) : reason.message
}

/**
 * R6: the fallback serves the model, so it runs. Only when what bars it is its own provider being closed
 * (the reason is the provider group's own); a model outside the limit, say, stays stopped whoever serves it.
 */
function fallbackServes(lookup: CurrentModel): boolean {
  if (lookup.status !== 'found' || !lookup.model.served_by) return false
  const reason = lookup.model.not_choosable_reason
  if (!reason) return true
  const group = lookup.group
  return group !== null && !group.callable && group.reason?.code === reason.code
}

/** R6: the words for a model the fallback serves while its own provider cannot be called, or null. */
export function runningThroughOf(lookup: CurrentModel): string | null {
  if (lookup.status !== 'found' || !fallbackServes(lookup)) return null
  return runningThrough(lookup.servedByLabel ?? lookup.model.served_by ?? '', lookup.model.serving_provider_label)
}

/** Why the stored model cannot run now, or null (a model the fallback serves runs). */
export function problemOf(lookup: CurrentModel): string | null {
  if (lookup.status === 'missing') return lookup.locked ? OUTSIDE_LOCK : named(RETIRED_STATE, RETIRED)
  if (lookup.status !== 'found' || fallbackServes(lookup)) return null
  if (lookup.model.not_choosable_reason) return reasonText(lookup.model.not_choosable_reason)
  if (!refusedKey(lookup.model, lookup.group)) return null
  return named(KEY_REFUSED_STATE, keyRefused(lookup.group?.label ?? lookup.model.serving_provider_label))
}

function statusOf(lookup: CurrentModel, problem: string | null): FieldView['status'] {
  const through = runningThroughOf(lookup)
  if (through) return { text: through, tone: 'muted' }
  if (problem) return { text: problem, tone: 'problem' }
  if (lookup.status === 'loading') return { text: CHECKING_MODEL, tone: 'muted' }
  if (lookup.status === 'failed') return { text: COULD_NOT_CHECK, tone: 'muted' }
  return null
}

export function fieldView({ value, lookup }: FieldFacts): FieldView {
  const found = lookup.status === 'found' ? lookup.model : null
  const problem = problemOf(lookup)
  return {
    name: found?.display_name ?? (value.model_id || null),
    servedBy: found && servedByAnother(found) ? found.serving_provider_label : null,
    whoPays: found ? whoPaysLabel(found.who_pays) : null,
    status: statusOf(lookup, problem),
    problem,
  }
}

/** The field button's name: what it is for, the model, the provider serving it and who pays. */
export function fieldLabel(label: string, view: FieldView): string {
  const parts = [view.name ?? CHOOSE_A_MODEL, view.servedBy ? servedBy(view.servedBy) : null, view.whoPays]
  return `${label}: ${parts.filter(Boolean).join(', ')}`
}
