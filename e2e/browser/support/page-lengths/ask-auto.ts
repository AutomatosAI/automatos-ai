import { expect, type Page } from '@playwright/test'

// PRD-315 fix 4.16: the Ask Auto button stands over the bottom right corner of a page, so a page ends with room
// for it. This scrolls the page to its end and names what is still under the button.

/** What a person reads or presses; a box that only holds other things may reach the corner. */
const WORDS_AND_CONTROLS = 'a, button, input, select, textarea, h1, h2, h3, h4, p, td, li'
const WORDS_SHOWN = 60

/** The words of everything on the page that is under the button once the page is at its end. */
function underAskAuto(page: Page): Promise<string[]> {
  return page.getByRole('button', { name: 'Ask Auto', exact: true }).evaluate((button, { selector, shown }) => {
    const main = document.querySelector('main')
    if (!main) return ['the page has no main']
    for (const box of [document.documentElement, main, ...Array.from(main.querySelectorAll('*'))]) {
      box.scrollTop = box.scrollHeight
    }
    const corner = button.getBoundingClientRect()
    return Array.from(main.querySelectorAll(selector))
      .filter((element) => {
        const box = element.getBoundingClientRect()
        return box.width > 0 && box.height > 0
          && box.left < corner.right && box.right > corner.left && box.top < corner.bottom && box.bottom > corner.top
      })
      .map((element) => (element.textContent ?? '').trim().slice(0, shown) || element.tagName.toLowerCase())
  }, { selector: WORDS_AND_CONTROLS, shown: WORDS_SHOWN })
}

export async function expectNothingUnderAskAuto(page: Page, name: string): Promise<void> {
  await expect.poll(() => underAskAuto(page), {
    message: `what the Ask Auto button stands on at the end of ${name}`,
  }).toEqual([])
}
