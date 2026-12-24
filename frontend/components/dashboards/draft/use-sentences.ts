'use client'

/**
 * PRD-300, the "Tell Auto" bar (A2, A6, A7) — the sentences said to Auto about one dashboard (open, or new and being
 * described), as state shared by both screens. It reuses the turn (`useDescribeTurn`: one chat continued across
 * sentences) and the holding store (`useHolding`: the draft held in Data's store, drawn with its figures), and adds the
 * list of exchanges kept in the browser:
 *
 * - Sending keeps the open change first, so changes stack in order; the field empties and the sentence shows on the
 *   card while Auto works. The draft that comes back is held at once and is open until Keep or Undo.
 * - Keep leaves the draft held: it joins the changes kept and not saved. Focus goes to the empty field.
 * - Undo puts back what was held before the sentence (earlier kept changes stay) and the sentence in the field,
 *   selected.
 * - Stop applies nothing: what was held before is put back and the sentence returns to the field. A failure does the
 *   same, so "nothing changed" is true; the sentence stays in the field for "Try again".
 * - `drop` (Discard, or a save) stops a turn still running, drops the draft and clears the list. A turn that ends
 *   after a drop changes nothing.
 * - `from`: the draft the screen has just put in the store (a change made by hand, kept as the unsaved change before
 *   the sentence is sent). The sentence starts from it: Undo, Stop and a failure put it back, and the marks compare
 *   with it. The store's change is not read back until the next render, so it is handed over here. What Auto answers
 *   is held as made from the same version as `from`, so saving it is refused when someone saved since.
 * - The request is told the document waiting unsaved before the sentence (`from`, or the draft held for this screen),
 *   or null when only the shown version is drawn, so an open dashboard can send it with the sentence.
 */
import { useRef, useState } from 'react'

import type { DescribeRequest } from '@/lib/dashboards/describe'
import type { HeldDraft } from '@/lib/dashboards/draft-store'
import type { PageMessage } from '@/lib/dashboards/types'

import { cardOf, endOf, keptOpen, openOf, patched, type Exchange, type Fate } from './exchanges'
import { diffSize, partDiff } from './part-diff'
import { useDescribeTurn, type DescribeTurn, type TurnEnd } from './use-describe-turn'
import { useField, type Field } from './use-field'
import { useHolding, type Holding } from './use-holding'

export interface SentencesInput {
  readonly workspaceId: string | undefined
  /** What the store holds, for whichever screen: Undo, Stop and a failure put it back. */
  readonly stored: HeldDraft | null
  /** The draft held for this screen. */
  readonly held: HeldDraft | null
  /** The document drawn when nothing is held here: the shown version, or null for a new dashboard. */
  readonly base: PageMessage | null
  /** The shown version a change is made from, held with each draft (`useHolding`); null for a new dashboard. */
  readonly baseVersion?: string | null
  /**
   * The request for a sentence, the tiles attached to it, the chat it continues, the document it starts from, and the
   * document waiting unsaved before it (the held draft's, or null when only the shown version is drawn).
   */
  readonly request: (
    sentence: string,
    tileIds: readonly string[],
    chatId: string | null,
    document: PageMessage | null,
    waiting: PageMessage | null,
  ) => DescribeRequest
}

export interface Sentences {
  readonly turn: DescribeTurn
  readonly field: Field
  readonly holding: Holding
  readonly exchanges: readonly Exchange[]
  readonly open: Exchange | null
  readonly card: Exchange | null
  /** Sends a sentence; ends with what became of it, or null when the draft was dropped while Auto worked. */
  readonly send: (sentence: string, tileIds: readonly string[], from?: HeldDraft) => Promise<Fate | null>
  /** Keeps the open change; the focus goes to the field unless `focus` is false. */
  readonly keep: (focus?: boolean) => void
  readonly undo: () => void
  readonly dismiss: () => void
  /** Discarded or saved: stops the turn, drops the draft and clears the list. */
  readonly drop: () => void
  /** Starts the next sentence in a new chat. */
  readonly forgetChat: () => void
}

interface Started {
  readonly id: number
  readonly sentence: string
  readonly before: HeldDraft | null
  readonly beforeDocument: PageMessage | null
}

function startedExchange(started: Started, tileIds: readonly string[]): Exchange {
  const { id, sentence, before, beforeDocument } = started
  return { id, sentence, tileIds, fate: 'working', words: null, after: null, failure: null, touched: 0, before, beforeDocument, dismissed: false }
}

/** How many tiles the draft a turn ended with touched against the document before it. */
function touchedBy(end: TurnEnd, before: PageMessage | null): number {
  return end.outcome.kind === 'drafted' ? diffSize(partDiff(before, end.outcome.draft.document)) : 0
}

export function useSentences(input: SentencesInput): Sentences {
  const turn = useDescribeTurn()
  const field = useField()
  const holding = useHolding(input.workspaceId, input.baseVersion ?? null)
  const [exchanges, setExchanges] = useState<readonly Exchange[]>([])
  const [chatId, setChatId] = useState<string | null>(null)
  const nextId = useRef(1)
  const open = openOf(exchanges)
  const patch = (id: number, change: Partial<Exchange>) => setExchanges((list) => patched(list, id, change))

  const send = async (sentence: string, tileIds: readonly string[], from?: HeldDraft) => {
    const held = from ?? input.held
    const started: Started = { id: nextId.current, sentence, before: from ?? input.stored, beforeDocument: held?.draft.document ?? input.base }
    nextId.current += 1
    setExchanges((list) => [...keptOpen(list), startedExchange(started, tileIds)])
    field.setText('')
    const since = holding.mark()
    const waiting = held === null ? null : started.beforeDocument
    const end = await turn.start(
      input.request(sentence, tileIds, held?.chatId ?? chatId, started.beforeDocument, waiting),
      (draft, chat) => holding.put(draft, chat, from?.baseVersion),
    )
    if (holding.mark() !== since) return null
    setChatId(end.chatId)
    // "Nothing was added" where there was something to add to: a draft held, or the shown version.
    const settled = endOf(end, held !== null || input.base !== null)
    if (settled.fate === 'stopped' || settled.fate === 'failed') {
      holding.restore(started.before)
      field.put(sentence)
    }
    patch(started.id, { ...settled, touched: touchedBy(end, started.beforeDocument) })
    return settled.fate
  }

  const keep = (focus = true) => {
    setExchanges(keptOpen)
    if (focus) field.focus()
  }
  const undo = () => {
    if (open === null) return
    holding.restore(open.before)
    patch(open.id, { fate: 'undone' })
    field.put(open.sentence, true)
  }
  const card = cardOf(exchanges)
  const dismiss = () => { if (card !== null) patch(card.id, { dismissed: true }) }
  const drop = () => {
    turn.stop()
    holding.clear()
    setExchanges([])
  }
  return { turn, field, holding, exchanges, open, card, send, keep, undo, dismiss, drop, forgetChat: () => setChatId(null) }
}
