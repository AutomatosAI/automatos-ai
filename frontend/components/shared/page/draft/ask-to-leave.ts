/**
 * PRD-315 8.2 — whether a move made from outside the page (⌘K, which is drawn above every page) may go ahead, or the
 * page asked about its unsaved changes instead. The move is tried as a plain click on a link, so it meets the one
 * guard every in-app link meets (./leave-listeners.ts): an unsaved draft it would lose stops the click and asks, and
 * Save or Discard then makes the move. The click never moves the page itself; the caller does, when nothing stopped it.
 */

/** True when nothing unsaved is lost by going to `href`; false when the page is asking, and will go there itself. */
export function mayLeaveFor(href: string): boolean {
  const link = document.createElement('a')
  link.href = href
  link.hidden = true
  let reached = false
  link.addEventListener('click', (event) => {
    event.preventDefault()
    reached = true
  })
  document.body.append(link)
  // Not bubbling: the guard watches on the way down, and nothing else should read this as the person's click.
  link.dispatchEvent(new MouseEvent('click', { bubbles: false, cancelable: true, button: 0 }))
  link.remove()
  return reached
}
