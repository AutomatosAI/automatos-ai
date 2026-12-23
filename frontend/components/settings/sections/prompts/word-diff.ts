/**
 * PRD-294 §4.5 — what differs between a case's two answers, word by word, so the result can strike through
 * what only the live answer says and underline what only the draft's says. A longest common subsequence over
 * words (and the spaces between them); when either answer is longer than `MAX_DIFF_WORDS`, each answer is shown
 * whole, marked as its own.
 *
 * A shared word counts for more than every space the two answers could share. Counted alike, two answers that
 * share one word and several spaces would keep the spaces and mark every word, the shared one too.
 */

export type WordKind = 'same' | 'added' | 'removed'

export interface WordPart {
  readonly kind: WordKind
  readonly text: string
}

/** Past this many words in either answer, the table would be too large to build in the browser. */
export const MAX_DIFF_WORDS = 1_500

const WORDS = /\s+|[^\s]+/g

/** More than the spaces two answers of `MAX_DIFF_WORDS` parts can share, so no run of spaces outweighs a word. */
const WORD_WEIGHT = MAX_DIFF_WORDS + 1
const SPACE_WEIGHT = 1

function weightOf(part: string): number {
  return part.trim() === '' ? SPACE_WEIGHT : WORD_WEIGHT
}

function wordsOf(text: string): string[] {
  return text.match(WORDS) ?? []
}

/** table[i][j]: the weight of the heaviest common run of a[i..] and b[j..]. */
function lcsTable(a: readonly string[], b: readonly string[]): number[][] {
  const table = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0))
  for (let i = a.length - 1; i >= 0; i -= 1) {
    for (let j = b.length - 1; j >= 0; j -= 1) {
      table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + weightOf(a[i]) : Math.max(table[i + 1][j], table[i][j + 1])
    }
  }
  return table
}

function joined(parts: readonly WordPart[]): WordPart[] {
  return parts.reduce<WordPart[]>((out, part) => {
    const last = out[out.length - 1]
    if (last && last.kind === part.kind) return [...out.slice(0, -1), { kind: part.kind, text: last.text + part.text }]
    return [...out, part]
  }, [])
}

/** The parts that turn `live` into `draft`: same, removed (only in live) and added (only in draft). */
export function wordDiff(live: string, draft: string): WordPart[] {
  const a = wordsOf(live)
  const b = wordsOf(draft)
  if (a.length > MAX_DIFF_WORDS || b.length > MAX_DIFF_WORDS) {
    return [{ kind: 'removed', text: live }, { kind: 'added', text: draft }]
  }
  const table = lcsTable(a, b)
  const parts: WordPart[] = []
  let i = 0
  let j = 0
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      parts.push({ kind: 'same', text: a[i] })
      i += 1
      j += 1
    } else if (j < b.length && (i === a.length || table[i][j + 1] >= table[i + 1][j])) {
      parts.push({ kind: 'added', text: b[j] })
      j += 1
    } else {
      parts.push({ kind: 'removed', text: a[i] })
      i += 1
    }
  }
  return joined(parts)
}

/** The parts one side shows: the live answer leaves out what was added, the draft's what was removed. */
export function sideOf(parts: readonly WordPart[], side: 'live' | 'draft'): WordPart[] {
  const hidden: WordKind = side === 'live' ? 'added' : 'removed'
  return parts.filter((part) => part.kind !== hidden)
}
