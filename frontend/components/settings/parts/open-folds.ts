/**
 * PRD-315 1.1, 1.11 — a link to something inside a closed card opens the card first.
 *
 * A card's rows stay in the page while it is closed, hidden, so a hash can name one that nobody can see. Before
 * the page scrolls to it, every closed card around it is asked to open, the outermost first; so is the card
 * itself when the hash names a card. The card opens itself (it holds its own state), so the choice is kept as if
 * the person had pressed its header.
 */

/** Marks a card's body: what is hidden while the card is closed. */
export const FOLD_BODY_ATTRIBUTE = 'data-fold-body'
/** Asks a closed card to open. Sent to its body. */
export const OPEN_FOLD_EVENT = 'automatos:open-fold'

const CLOSED_BODY = `[${FOLD_BODY_ATTRIBUTE}][hidden]`

function closedAround(target: Element): Element[] {
  const outer = target.parentElement?.closest(CLOSED_BODY) ?? null
  return outer ? [...closedAround(outer), outer] : []
}

/** The body of the card the target is, when the target is a closed card and not something inside one. */
function ownClosedBody(target: Element): Element[] {
  const own = target.querySelector(`:scope > ${CLOSED_BODY}`)
  return own ? [own] : []
}

/** A closed card around `target` hides it. */
export function isFoldedAway(target: Element): boolean {
  return closedAround(target).length > 0
}

/** Asks every closed card that hides `target`, or that `target` is, to open. Says whether any had to. */
export function openFoldsFor(target: Element): boolean {
  const closed = [...closedAround(target), ...ownClosedBody(target)]
  closed.forEach((body) => body.dispatchEvent(new CustomEvent(OPEN_FOLD_EVENT)))
  return closed.length > 0
}
