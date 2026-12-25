// Inline content helpers (PRD-167 S5).
//
// The dependency-free editor authors a block's inline content as a plain string with
// {{path}} variable tokens. These helpers convert between that string and the canonical
// Inline[] run model, so what the user types resolves live in the preview pane and the
// marks and fallbacks the string cannot show are kept. (When Plate lands, this seam is
// where the adapter replaces the string model — see the S1 memo.)

import type { Inline, Mark, TextRun, VariableRun } from './types'

const TOKEN_RE = /\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}/g

const runText = (run: Inline): string => (run.type === 'variable' ? `{{${run.path}}}` : run.text)

/** The marks on each character of the string a content is edited as. */
const marksByCharacter = (content: Inline[]): (Mark[] | undefined)[] =>
  content.flatMap((run) => Array.from({ length: runText(run).length }, () => (run.type === 'text' ? run.marks : undefined)))

function sharedStart(before: string, after: string, most: number): number {
  let n = 0
  while (n < most && before[n] === after[n]) n += 1
  return n
}

function sharedEnd(before: string, after: string, most: number): number {
  let n = 0
  while (n < most && before[before.length - 1 - n] === after[after.length - 1 - n]) n += 1
  return n
}

/** What an edit left alone: this many characters at the start, and this many at the end. */
interface Untouched {
  readonly start: number
  readonly end: number
}

/**
 * Compares the two texts. An edit leaves the cursor right behind what it changed, so the text after the cursor is
 * matched first: that tells two equal variables apart when one of them was added or deleted.
 */
function untouchedBy(before: string, after: string, caret: number): Untouched {
  const most = Math.min(before.length, after.length)
  const behindCaret = sharedEnd(before, after, Math.min(most, after.length - caret))
  const start = sharedStart(before, after, most - behindCaret)
  return { start, end: sharedEnd(before, after, most - start) }
}

/**
 * The marks on each character of the edited text. Characters the edit left alone keep
 * theirs; new ones take the marks of what they replace, or of the character before them.
 */
function marksAfterEdit(text: string, previous: Inline[], { start, end }: Untouched): (Mark[] | undefined)[] {
  const marks = marksByCharacter(previous)
  const replaced = start + end < marks.length
  const added = marks[replaced ? start : Math.max(0, start - 1)]
  return [
    ...marks.slice(0, start),
    ...Array.from({ length: text.length - start - end }, () => added),
    ...marks.slice(marks.length - end),
  ]
}

/** One stretch of plain text as runs, a new run wherever the marks change. */
function textRuns(text: string, marks: (Mark[] | undefined)[]): TextRun[] {
  const keyAt = (i: number) => (marks[i] ?? []).join()
  const starts = Array.from({ length: text.length }, (_, i) => i).filter((i) => i === 0 || keyAt(i) !== keyAt(i - 1))
  return starts.map((from, n): TextRun => {
    const run: TextRun = { type: 'text', text: text.slice(from, starts[n + 1]) }
    return marks[from]?.length ? { ...run, marks: marks[from] } : run
  })
}

const startOf = (token: RegExpMatchArray): number => token.index ?? 0
const endOf = (token: RegExpMatchArray): number => startOf(token) + token[0].length

/**
 * The variable each token stands for, with its fallback. A token the edit left alone is the variable that stood there;
 * one inside the edited text takes the next variable of its path that is left over, or is a new one.
 */
function variablesAfterEdit(text: string, tokens: RegExpMatchArray[], previous: Inline[], { start, end }: Untouched): VariableRun[] {
  const moved = text.length - serializeInline(previous).length
  const placed = previous.flatMap((run, i) =>
    run.type === 'variable' ? [{ run, at: serializeInline(previous.slice(0, i)).length }] : [])
  const stood = tokens.map((token) => {
    if (endOf(token) <= start) return placed.find(({ at }) => at === startOf(token))
    if (startOf(token) >= text.length - end) return placed.find(({ at }) => at === startOf(token) - moved)
    return undefined
  })
  const leftOver = placed.filter((variable) => !stood.includes(variable))
  return tokens.map((token, i) => {
    const path = token[1]
    const nth = tokens.slice(0, i).filter((earlier, j) => !stood[j] && earlier[1] === path).length
    const found = stood[i] ?? leftOver.filter(({ run }) => run.path === path)[nth]
    return found?.run ?? { type: 'variable', path }
  })
}

/**
 * "Dear {{user.name}}," -> [text "Dear ", variable user.name, text ","]
 *
 * The string has no room for bold text or a variable's fallback, so an edit passes the
 * content it started from, and where it left the cursor, and those carry over.
 */
export function parseInline(text: string, previous: Inline[] = [], caret: number = text.length): Inline[] {
  const untouched = untouchedBy(serializeInline(previous), text, caret)
  const marks = marksAfterEdit(text, previous, untouched)
  const between = (from: number, to: number) => textRuns(text.slice(from, to), marks.slice(from, to))
  const tokens = Array.from(text.matchAll(TOKEN_RE))
  const variables = variablesAfterEdit(text, tokens, previous, untouched)
  const runs = tokens.flatMap((token, i): Inline[] => [
    ...between(i === 0 ? 0 : endOf(tokens[i - 1]), startOf(token)),
    variables[i],
  ])
  return [...runs, ...between(tokens.length === 0 ? 0 : endOf(tokens[tokens.length - 1]), text.length)]
}

// Inline[] -> "Dear {{user.name}},"
export function serializeInline(content: Inline[]): string {
  return (content || []).map(runText).join('')
}

// Insert a {{path}} token into a string at a cursor position.
export function insertToken(text: string, cursor: number, path: string): string {
  const token = `{{${path}}}`
  const at = cursor < 0 || cursor > text.length ? text.length : cursor
  return text.slice(0, at) + token + text.slice(at)
}

let _idCounter = 0
// Stable-ish client id for new blocks (not persisted as meaningful — just a React key
// and a schema `id`). Avoids Math.random for determinism in tests.
export function newBlockId(prefix = 'b'): string {
  _idCounter += 1
  return `${prefix}-${Date.now().toString(36)}-${_idCounter}`
}
