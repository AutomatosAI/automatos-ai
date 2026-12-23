/**
 * PRD-316 §4.3 — which lines of a change come and go.
 *
 * Inside a hunk every line is counted, as its header says, so a new line that begins with `++` is an added line and
 * never passes for a file's name. A line outside the counts that begins with `+` or `-` is only a name when it
 * reads as one. The mark for a missing last newline (`\ No newline at end of file`) is on neither side, so it
 * counts for neither.
 */
export type LineKind = 'added' | 'removed' | 'place' | 'same'
export interface DiffLine { readonly kind: LineKind; readonly text: string }

interface Left { readonly old: number; readonly now: number }

const HUNK = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/
const FILE = /^(--- |\+\+\+ )/
const NO_NEWLINE = '\\'
const NONE: Left = { old: 0, now: 0 }

const byItsMark = (text: string): LineKind => (text.startsWith('+') ? 'added' : text.startsWith('-') ? 'removed' : 'same')

function read(text: string, left: Left): readonly [LineKind, Left] {
  if (text.startsWith(NO_NEWLINE)) return ['place', left]
  if (left.old > 0 || left.now > 0) {
    const kind = byItsMark(text)
    return [kind, { old: left.old - (kind === 'added' ? 0 : 1), now: left.now - (kind === 'removed' ? 0 : 1) }]
  }
  const hunk = HUNK.exec(text)
  if (hunk) return ['place', { old: Number(hunk[1] ?? 1), now: Number(hunk[2] ?? 1) }]
  return [FILE.test(text) ? 'place' : byItsMark(text), NONE]
}

export function diffLines(diff: string): readonly DiffLine[] {
  let left = NONE
  return diff.replace(/\n$/, '').split('\n').map((text) => {
    const [kind, next] = read(text, left)
    left = next
    return { kind, text }
  })
}
