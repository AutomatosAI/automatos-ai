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

/** `onAtLatest` hears whether the end is on screen (or about to be): when it is not, the arrow shows. */
export function createLatestFollower(onAtLatest: (atLatest: boolean) => void): LatestFollower {
  let list: HTMLElement | null = null
  let watcher: ResizeObserver | null = null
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
  /** A list that left the page or is hidden has no position to read. */
  const shown = (): HTMLElement | null => (list?.isConnected && list.clientHeight > 0 ? list : null)

  const read = () => {
    const node = shown()
    if (!node) return
    following = followsNow(following, lastTop, node)
    remember(node)
  }
  const settle = () => {
    read() // first: a scroll the browser has not told us of yet still counts
    const node = shown()
    if (node && following) place(node, node.scrollHeight)
  }
  const detach = () => {
    list?.removeEventListener('scroll', read)
    watcher?.disconnect()
    list = null
    watcher = null
  }

  return {
    attach(node) {
      if (node === list) return
      detach()
      list = node
      place(node, following ? node.scrollHeight : node.scrollHeight - node.clientHeight - lastFromEnd)
      node.addEventListener('scroll', read, { passive: true })
      if (typeof ResizeObserver === 'undefined') return
      watcher = new ResizeObserver(settle)
      watcher.observe(node)
      if (node.firstElementChild) watcher.observe(node.firstElementChild)
    },
    settle,
    goToLatest(behavior) {
      following = true
      if (!list) return
      if (behavior === 'smooth') list.scrollTo({ top: list.scrollHeight, behavior })
      else list.scrollTop = list.scrollHeight
      remember(list)
    },
    detach,
  }
}
