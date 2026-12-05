/**
 * PRD-293 §4.8, US-307 — Enter in "Search settings" opens the selected result the way a click on it does: a
 * click on its link. So the key meets every guard a click meets, the leave question first (a section with an
 * unsaved change catches the click before the link's own handler, shared/page/draft/leave-guard.tsx), and
 * otherwise the link moves the page in place, as a click would.
 */

/** The result's link in `results`, by its address. */
function resultLink(results: HTMLElement, href: string): HTMLAnchorElement | null {
  const links = Array.from(results.querySelectorAll<HTMLAnchorElement>('a[href]'))
  return links.find((link) => link.getAttribute('href') === href) ?? null
}

/** Clicks the result whose address is `href`, as a plain left click; nothing when it is not drawn. */
export function openResultLikeAClick(results: HTMLElement | null, href: string): void {
  const link = results ? resultLink(results, href) : null
  link?.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }))
}
