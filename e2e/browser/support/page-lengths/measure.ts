import { expect, type Page } from '@playwright/test'

// PRD-315 section 6: how long a page is, in screens. Most pages here scroll inside a box beside the menu,
// not in the window, so the page's own scroller is looked for: a box that scrolls up and down, takes at
// least half the window each way, and has the most in it. The length is what the box holds divided by
// what it shows.

/** The page's own scroller, in CSS pixels. */
export interface Scroller {
  /** Everything it holds, top to bottom. */
  readonly content: number
  /** What it shows at once. */
  readonly shown: number
}

export interface Size {
  readonly width: number
  readonly height: number
}

/** A box narrower or shorter than this share of the window is a list on the page, not the page. */
const LEAST_SHARE = 0.5
const STILL_GAP_MS = 250
/** This many readings in a row that agree: the page has stopped growing. */
const STILL_READINGS = 3
const STILL_WITHIN_MS = 15_000
/** Rounding between a box's drawn size and its content's. */
const ROUNDING_PX = 1

/** The page's own scroller now; the window itself when no box is one. */
export function readScroller(page: Page): Promise<Scroller> {
  return page.evaluate((leastShare) => {
    const view = { width: window.innerWidth, height: window.innerHeight }
    const isPageScroller = (element: Element): boolean => {
      const { clientWidth, clientHeight } = element
      if (clientWidth < view.width * leastShare || clientHeight < view.height * leastShare) return false
      // Taller than the window: it grows with what it holds, and something around it does the scrolling.
      if (clientHeight > view.height) return false
      return /^(auto|scroll)$/.test(getComputedStyle(element).overflowY)
    }
    const root = document.scrollingElement ?? document.documentElement
    const boxes = Array.from(document.querySelectorAll('body *')).filter(isPageScroller)
    const fullest = [root, ...boxes].reduce((most, box) => (box.scrollHeight > most.scrollHeight ? box : most))
    return { content: fullest.scrollHeight, shown: fullest === root ? view.height : fullest.clientHeight }
  }, LEAST_SHARE)
}

/** The page's scroller once the page has stopped growing: its reads have landed and its cards are drawn. */
export async function settledScroller(page: Page): Promise<Scroller> {
  const deadline = Date.now() + STILL_WITHIN_MS
  let last = await readScroller(page)
  let same = 1
  while (same < STILL_READINGS) {
    if (Date.now() > deadline) throw new Error(`The page was still changing height after ${STILL_WITHIN_MS} ms.`)
    await page.waitForTimeout(STILL_GAP_MS)
    const next = await readScroller(page)
    same = next.content === last.content && next.shown === last.shown ? same + 1 : 1
    last = next
  }
  return last
}

/** 1 for a page that fits, 2 for one with a second screen under it. */
export function screensOf({ content, shown }: Scroller): number {
  return content / shown
}

/**
 * How far the page goes past the right edge, in pixels: the window's own sideways scroll, or that of a box
 * that takes the window's width. A strip that scrolls sideways on purpose (a row of tabs) is not one: it is
 * shorter than half the window.
 */
function sidewaysOverflow(page: Page): Promise<number> {
  return page.evaluate((leastShare) => {
    const root = document.documentElement
    const wide = Array.from(document.querySelectorAll('body *')).filter((element) => (
      element.clientWidth >= window.innerWidth * leastShare
      && element.clientHeight >= window.innerHeight * leastShare
      && /^(auto|scroll)$/.test(getComputedStyle(element).overflowX)
    ))
    return Math.max(root.scrollWidth - window.innerWidth, ...wide.map((element) => element.scrollWidth - element.clientWidth))
  }, LEAST_SHARE)
}

export async function expectNoSidewaysScroll(page: Page, name: string): Promise<void> {
  await expect.poll(() => sidewaysOverflow(page), {
    message: `${name} goes past the right edge of the window by this many pixels`,
  }).toBeLessThanOrEqual(ROUNDING_PX)
}
