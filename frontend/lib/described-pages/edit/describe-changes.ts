/**
 * PRD-288 Wave 3 (§11.6), on PRD-300's message: a comparison's `changes` in plain words: "The list open: columns and
 * filters changed". Each part is named by its catalogue name and id; a part only one side has is
 * "added" or "removed".
 */
import type { PageMessage } from '@/lib/dashboards/types'

import type { PageChange, PageComparison } from '../types'
import { CHANGE_WORDS, componentWords, joinWords, propName } from './labels'

/** The server's name for a change to the page itself, not to one of its parts. */
const PAGE_ITSELF = '(page)'
const LOCK_CHANGED = 'The page: whether it is locked changed'

function nameOf(id: string, documents: readonly PageMessage[]): string {
  const found = documents
    .flatMap((document) => document.createSurface.components)
    .find((component) => component.id === id)
  return found === undefined ? id : `${componentWords(found.component)} ${id}`
}

/** One change as a sentence. `changed` names the properties; `added` and `removed` need none. */
export function describeChange(change: PageChange, documents: readonly PageMessage[]): string {
  if (change.component === PAGE_ITSELF && change.props.length === 1 && change.props[0] === 'locked') {
    return LOCK_CHANGED
  }
  const name = nameOf(change.component, documents)
  const word = CHANGE_WORDS[change.change] ?? change.change
  if (change.change === 'changed' && change.props.length > 0) {
    return `${name}: ${joinWords(change.props.map(propName))} ${word}`
  }
  return `${name}: ${word}`
}

export function describeChanges(comparison: PageComparison): readonly string[] {
  const documents = [comparison.left.document, comparison.right.document]
  return comparison.changes.map((change) => describeChange(change, documents))
}
