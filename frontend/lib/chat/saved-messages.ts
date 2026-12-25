/**
 * The conversation on screen beside the server's saved copy of it (GET /api/chat/{id}/messages).
 *
 * A message sent on this page has an id the browser made, so its saved row cannot be found by id. A reply can: the
 * turn's `chat-id` frame names the id it is saved under (consumers/chatbot/reply_id.py) and useChat takes that id. The
 * person's own message is found by its place: the newest saved row of theirs that comes before everything already
 * found after it and holds the same text and attachments. The saved rows and the ones on screen are in the same order,
 * so the same words sent twice are never mistaken for one another. Pure.
 */
import { savedTurnError, storedSource } from '@/lib/chat/message-text'
import type { AskedAgain } from '@/lib/chat/retry'
import type { ChatMessage } from '@/types'

type LoosePart = { readonly type?: unknown; readonly text?: unknown; readonly attachment_id?: unknown }

/** Whose saved rows a turn writes itself, beside those with no source: a voice turn's, and a failed turn's note. */
const TURN_ORIGINS: ReadonlySet<unknown> = new Set(['voice', 'turn_error'])
/** The code on the note a stopped turn leaves (consumers/chatbot/turn_errors.py CODE_TURN_STOPPED). */
const TURN_STOPPED_CODE = 'turn_stopped'
const NOT_FOUND = -1

/** What a message says, part by part, as the copy on screen and the saved one both hold it. */
function saidIn(message: ChatMessage): string {
  const parts = (message.parts ?? []) as readonly LoosePart[]
  return JSON.stringify(parts.map((part) => [part.type, part.text || null, part.attachment_id || null]))
}

/** Where the person's message `sent` is saved: the newest row before `before` that says the same and is not on screen under its own id. */
function placeOfSent(sent: ChatMessage, saved: readonly ChatMessage[], before: number, shownIds: ReadonlySet<string>): number {
  const said = saidIn(sent)
  for (let index = before - 1; index >= 0; index -= 1) {
    const row = saved[index]
    if (row.role === 'user' && !storedSource(row) && !shownIds.has(row.id) && saidIn(row) === said) return index
  }
  return NOT_FOUND
}

/** The saved rows that are on screen: the row's id to the id its message has on screen. */
function shownRows(shown: readonly ChatMessage[], saved: readonly ChatMessage[]): ReadonlyMap<string, string> {
  const placeOf = new Map(saved.map((row, index) => [row.id, index] as const))
  const shownIds = new Set(shown.map((message) => message.id))
  const found = new Map<string, string>()
  let before = saved.length
  for (let index = shown.length - 1; index >= 0; index -= 1) {
    const message = shown[index]
    const place = placeOf.get(message.id) ?? (message.role === 'user' ? placeOfSent(message, saved, before, shownIds) : NOT_FOUND)
    if (place === NOT_FOUND) continue
    found.set(saved[place].id, message.id)
    before = Math.min(before, place)
  }
  return found
}

/** Whether a turn wrote this row itself, and no background producer did (consumers/chatbot/model_history.py reads the rows the same way). */
function isTurnsOwn(row: ChatMessage): boolean {
  const source = storedSource(row)
  return !source || TURN_ORIGINS.has(source.origin)
}

/**
 * The rows of the turns Regenerate replaced on this screen. A message on screen keeps how many times it was asked again
 * (lib/chat/retry.ts): each time replaced the newest turn before it that says the same, spoken or typed, and left the
 * screen. The same words sent on another device are a turn of their own.
 */
function replacedRows(
  shown: readonly ChatMessage[],
  saved: readonly ChatMessage[],
  onScreen: ReadonlyMap<string, string>,
): ReadonlySet<string> {
  const placeOf = new Map(saved.map((row, index) => [onScreen.get(row.id), index] as const))
  const questions = shown.flatMap((message: ChatMessage & AskedAgain) => {
    const place = placeOf.get(message.id)
    if (!message.askedAgain || place === undefined) return []
    const said = saidIn(message)
    const same = saved.slice(0, place).filter((row) => row.role === 'user' && !onScreen.has(row.id) && saidIn(row) === said)
    return same.slice(-message.askedAgain).map((row) => row.id)
  })
  const replaced = new Set<string>(questions)
  let question = ''
  for (const row of saved) {
    if (row.role === 'user') question = row.id
    else if (replaced.has(question) && isTurnsOwn(row)) replaced.add(row.id)
  }
  return replaced
}

/** The reply on screen that shows the failure a note saved after the message `id` stands for: that message, or the one right below it. */
function failedReplyAt(shown: readonly ChatMessage[], id: string | null): string | null {
  const at = shown.findIndex((message) => message.id === id)
  if (at === NOT_FOUND) return null
  return shown.slice(at, at + 2).find((message) => message.error)?.id ?? null
}

/**
 * `shown` with the saved messages it lacks, each after the message it was saved after, so one that lands while a reply
 * is being written goes above that reply; `shown` itself when it lacks none. Left out: a turn Regenerate replaced, and
 * the note of a turn asked on this screen when its failed reply is still there or the person stopped it.
 */
export function withMissingSaved(shown: ChatMessage[], saved: readonly ChatMessage[]): ChatMessage[] {
  const onScreen = shownRows(shown, saved)
  const replaced = replacedRows(shown, saved, onScreen)
  const missingAfter = new Map<string | null, readonly ChatMessage[]>()
  let after: string | null = null
  saved.forEach((row) => {
    const shownId = onScreen.get(row.id)
    if (shownId !== undefined) {
      after = shownId
      return
    }
    if (replaced.has(row.id)) return
    const missing: readonly ChatMessage[] = missingAfter.get(after) ?? []
    const askedOnScreen = !missing.some((message) => message.role === 'user')
    if (savedTurnError(row) !== null && askedOnScreen) {
      const failed = failedReplyAt(shown, after)
      if (failed !== null) after = failed
      if (failed !== null || storedSource(row)?.code === TURN_STOPPED_CODE) return
    }
    missingAfter.set(after, [...missing, row])
  })
  if (missingAfter.size === 0) return shown
  return [
    ...(missingAfter.get(null) ?? []),
    ...shown.flatMap((message) => [message, ...(missingAfter.get(message.id) ?? [])]),
  ]
}

/** Whether the newest message of the person's has its turn's reply, or the note a failed turn leaves, saved after it. */
export function newestTurnIsAnswered(saved: readonly ChatMessage[]): boolean {
  const asked = saved.map((row) => row.role).lastIndexOf('user')
  return saved.slice(asked + 1).some(isTurnsOwn)
}
