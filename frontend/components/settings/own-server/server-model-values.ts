/**
 * PRD-285 §5.4: the add and edit form's values, and the check before they are sent.
 *
 * The size a model reads is required and is never guessed: it comes from the server when
 * the server reports it, else the person types it. The backend makes the final check (a
 * model too small to work is refused with 422 and the reason); this only stops a form
 * that is empty or not a number.
 */
import type { CatalogModel } from '@/components/models/model-types'
import type { OwnServerModelChanges, OwnServerModelCreate, ServerModelFormValues } from './own-server-types'

export const NAME_REQUIRED = "Enter the model's name, as your server calls it."
export const SIZE_REQUIRED = 'Enter how many tokens the model reads, a whole number above 0.'
export const OUTPUT_INVALID = 'The most it may write must be a whole number above 0, or left empty.'

/** The most a size field may hold (the backend refuses a larger number too). */
export const MAX_TOKEN_COUNT = 10_000_000

const WHOLE_NUMBER = /^\d+$/

/** A new model's values: tools on, images and thinking off (PRD-285 §5.4), the size when the server gave one. */
export function newModelValues(modelId = '', contextWindow: number | null = null): ServerModelFormValues {
  return {
    model_id: modelId,
    context_window: contextWindow && contextWindow > 0 ? String(contextWindow) : '',
    max_output_tokens: '',
    supports_functions: true,
    supports_vision: false,
    supports_reasoning: false,
  }
}

/** An added model's values, to change them. */
export function addedModelValues(model: CatalogModel): ServerModelFormValues {
  return {
    model_id: model.model_id,
    context_window: model.context_window > 0 ? String(model.context_window) : '',
    max_output_tokens: model.max_output_tokens > 0 ? String(model.max_output_tokens) : '',
    supports_functions: model.supports_functions,
    supports_vision: model.supports_vision,
    supports_reasoning: model.supports_reasoning ?? false,
  }
}

/** A whole number from 1 to MAX_TOKEN_COUNT, or null for anything else (empty, a decimal, text). */
function positiveWhole(text: string): number | null {
  const trimmed = text.trim()
  if (!WHOLE_NUMBER.test(trimmed)) return null
  const value = Number(trimmed)
  return value > 0 && value <= MAX_TOKEN_COUNT ? value : null
}

export type ReadValues = { ok: true; body: OwnServerModelCreate } | { ok: false; error: string }

/** The body to send, or the reason the form cannot be sent yet. */
export function readModelValues(values: ServerModelFormValues): ReadValues {
  const modelId = values.model_id.trim()
  if (!modelId) return { ok: false, error: NAME_REQUIRED }
  const contextWindow = positiveWhole(values.context_window)
  if (contextWindow === null) return { ok: false, error: SIZE_REQUIRED }
  const hasOutput = values.max_output_tokens.trim() !== ''
  const maxOutput = hasOutput ? positiveWhole(values.max_output_tokens) : null
  if (hasOutput && maxOutput === null) return { ok: false, error: OUTPUT_INVALID }
  const body: OwnServerModelCreate = {
    model_id: modelId,
    context_window: contextWindow,
    supports_functions: values.supports_functions,
    supports_vision: values.supports_vision,
    supports_reasoning: values.supports_reasoning,
    ...(maxOutput === null ? {} : { max_output_tokens: maxOutput }),
  }
  return { ok: true, body }
}

/**
 * The PATCH body for an added model: everything the form holds but its name, which does not
 * change. "Most it may write" goes only when it changed: a new number as itself, a cleared
 * field as `null` (the backend then resets it to the default); left as it was, it is left out.
 */
export function changesOf(body: OwnServerModelCreate, original: ServerModelFormValues): OwnServerModelChanges {
  const before = positiveWhole(original.max_output_tokens)
  const after = body.max_output_tokens ?? null
  return {
    context_window: body.context_window,
    supports_functions: body.supports_functions,
    supports_vision: body.supports_vision,
    supports_reasoning: body.supports_reasoning,
    ...(after === before ? {} : { max_output_tokens: after }),
  }
}
