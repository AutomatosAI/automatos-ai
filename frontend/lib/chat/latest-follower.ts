/**
 * PRD-315 2.13: keeps a chat's list at its latest message, until the person scrolls up to read.
 *
 * It follows the end until the person scrolls away from it, and again once they scroll back. Only the
 * person's own scrolling decides: a message, an image or a card that grows moves the end, never the
 * person. While it follows, every growth is answered before the browser paints (a ResizeObserver runs
 * between layout and paint), so opening a chat shows its end at once, with no jump to be seen.
 */

/** Scrolled down to within this of the end, the person is following it again. */
const NEAR_END_PX = 50
/** Browsers round scroll positions: this close is the end. */
const AT_END_PX = 2

export interface LatestFollower {
  /** Takes over `node`, the list on screen now, and puts it at the end or where the person was reading. */
  attach(node: HTMLElement): void
  /** Something in the list changed: stay at the end, if that is where the person is. */
  settle(): void
  /** Go to the end and follow it from there. */
  goToLatest(behavior: ScrollBehavior): void
  detach(): void
}

const fromEndOf = (node: HTMLElement): number => node.scrollHeight - node.scrollTop - node.clientHeight

/** Whether the person follows the end, from where the list was read last and where it is now. */
function followsNow(following: boolean, lastTop: number, node: HTMLElement): boolean {
  const fromEnd = fromEndOf(node)
  if (fromEnd <= AT_END_PX) return true
  if (node.scrollTop < lastTop) return false
  if (node.scrollTop > lastTop && fromEnd < NEAR_END_PX) return true
  return following
}

/** A list that left the page or is hidden has no position to read. */
const onScreen = (node: HTMLElement | null): HTMLElement | null => (node?.isConnected && node.clientHeight > 0 ? node : null)

function scrollToEnd(node: HTMLElement, behavior: ScrollBehavior): void {
  if (behavior === 'smooth') node.scrollTo({ top: node.scrollHeight, behavior })
  else node.scrollTop = node.scrollHeight
}

/** Hears the list scroll and grow, until the function it returns is called. */
function listen(node: HTMLElement, onScroll: () => void, onGrow: () => void): () => void {
  node.addEventListener('scroll', onScroll, { passive: true })
  const watcher = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(onGrow)
  watcher?.observe(node)
  if (node.firstElementChild) watcher?.observe(node.firstElementChild)
  return () => {
    node.removeEventListener('scroll', onScroll)
    watcher?.disconnect()
  }
}

/** `onAtLatest` hears whether the end is on screen (or about to be): when it is not, the arrow shows. */
export function createLatestFollower(onAtLatest: (atLatest: boolean) => void): LatestFollower {
  let list: HTMLElement | null = null
  let stopListening: (() => void) | null = null
  let following = true
  let lastTop = 0
  let lastFromEnd = 0

  const remember = (node: HTMLElement) => {
    lastTop = node.scrollTop
    lastFromEnd = fromEndOf(node)
    onAtLatest(following || lastFromEnd < NEAR_END_PX)
  }
  const place = (node: HTMLElement, top: number) => {
    node.scrollTop = top
    remember(node)
  }

  const read = () => {
    const node = onScreen(list)
    if (!node) return
    following = followsNow(following, lastTop, node)
    remember(node)
  }
  const settle = () => {
    read() // first: a scroll the browser has not told us of yet still counts
    const node = onScreen(list)
    if (node && following) place(node, node.scrollHeight)
  }
  const detach = () => {
    stopListening?.()
    stopListening = null
    list = null
  }

  return {
    attach(node) {
      if (node === list) return
      detach()
      list = node
      place(node, following ? node.scrollHeight : node.scrollHeight - node.clientHeight - lastFromEnd)
      stopListening = listen(node, read, settle)
    },
    settle,
    goToLatest(behavior) {
      following = true
      if (!list) return
      scrollToEnd(list, behavior)
      remember(list)
    },
    detach,
  }
}
