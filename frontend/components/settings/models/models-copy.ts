/**
 * PRD-287 §4.5 — the words of the Models parts outside Settings → Models' own section: updating the model lists,
 * Replace's outcomes and All models. Where the server sends a sentence (a refusal, a provider's reason), the
 * screens show the server's sentence; this file holds the words for what the server sends no sentence for.
 * Settings → Models' own words are in `../sections/models/copy.ts`.
 */

// Updating the model lists
export function listUpdated(count: number): string {
  return count === 1 ? 'The list was updated.' : `The lists of ${count} providers were updated.`
}

export function listNotUpdated(failures: readonly string[]): string {
  return `Some lists could not be updated. ${failures.join(' ')}`
}

// Replace
export function oldKeyNotRemoved(message: string): string {
  return `The new key works and is saved, but the old key could not be deleted: ${message}`
}

export function failedKeyNotRemoved(message: string): string {
  return `The new key did not work and the old key stays, but the new key could not be deleted: ${message}`
}

export const NEW_KEY_NOT_CHECKED = 'The new key could not be checked.'

// All models
export const ALL_MODELS_TITLE = 'All models'
export const ALL_MODELS_DESCRIPTION = 'Every model this workspace can see, the same rows as the model popup, to read and search.'
export const LINKED_MODEL_MISSING = 'The model that link names is not in this install’s list.'
