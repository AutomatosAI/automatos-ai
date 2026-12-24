/**
 * Whether a ticket has a result. The board's light list leaves the result itself out and says `has_result`; an older
 * server, and a ticket read on its own, answer with the result. Either way a ticket is read through here.
 */

export interface CardResult {
  readonly result?: any
  readonly has_result?: boolean
}

export function hasResult(ticket: CardResult): boolean {
  return ticket.has_result === true || Boolean(ticket.result)
}

/** The result as a ticket keeps it: what the server sent, and whether there is one. */
export function cardResultOf(item: CardResult): CardResult {
  return { result: item.result, has_result: hasResult(item) }
}
