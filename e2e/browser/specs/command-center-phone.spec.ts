import { expect, test, type Page } from '@playwright/test'
import { chooseCoreStyle, STUDIO_STYLE } from '../support/hello-theme'

// #2084: on a phone, with the numbers showing, the Command Center's number cards left the section
// under them a strip of its own bottom padding (32 px). The section now keeps its height and the
// page scrolls; Board and Calendar keep an inner scroll, never shorter than the panel floor.

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const PHONE = { width: 375, height: 812 }
const WORKSPACE_PATH = '/api/workspaces/current'
const SECTION_BODY = '.cc-page .cc-work > .cc-body'
/** The low end of --cc-panel-floor-min in frontend/app/globals.css. */
const PANEL_FLOOR_PX = 280
/** Rounding between a box's drawn height and its content's. */
const ROUNDING_PX = 1

async function openSection(page: Page, section: string): Promise<void> {
  await page.setViewportSize(PHONE)
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)
  // The page asks for its workspace once it is live. Before that its buttons are drawn and a press does nothing.
  const live = page.waitForRequest((request) => new URL(request.url()).pathname === WORKSPACE_PATH)
  await page.goto(`/command-center/${section}`)
  await live
  // PRD-315 4.9: the numbers start folded to one line; this is about the page with all of them on it.
  await page.getByRole('button', { name: 'Show the numbers' }).click()
  await expect(page.getByRole('button', { name: 'Hide the numbers' })).toBeVisible()
  await expect(page.locator(SECTION_BODY)).toBeAttached()
}

function heights(page: Page): Promise<{ drawn: number; content: number }> {
  return page.locator(SECTION_BODY).evaluate((body) => ({ drawn: body.clientHeight, content: body.scrollHeight }))
}

test.describe('the Command Center on a phone, with the numbers showing', () => {
  for (const section of ['governance', 'activity', 'questions', 'watchlist']) {
    test(`${section} is drawn whole, and the page scrolls to it`, { tag: '@smoke' }, async ({ page }) => {
      await openSection(page, section)
      await expect.poll(async () => {
        const { drawn, content } = await heights(page)
        return content - drawn
      }).toBeLessThanOrEqual(ROUNDING_PX)
      // The parts above can still be loading: one that arrives after the scroll pushes the section down again, so the
      // scroll is asked for until the section is in view.
      const body = page.locator(SECTION_BODY)
      await expect.poll(() => body.evaluate((section) => {
        section.scrollIntoView({ block: 'end' })
        const { top, bottom } = section.getBoundingClientRect()
        return bottom > 0 && top < window.innerHeight
      })).toBe(true)
      await expect(body).toBeInViewport()
    })
  }

  for (const section of ['board', 'calendar']) {
    test(`${section} keeps a readable height and its own scroll`, { tag: '@smoke' }, async ({ page }) => {
      await openSection(page, section)
      // The body is on the page before it is laid out, so its height is waited for, as above.
      await expect.poll(async () => (await heights(page)).drawn).toBeGreaterThanOrEqual(PANEL_FLOOR_PX)
      await expect(page.locator(SECTION_BODY)).toHaveCSS('overflow-y', 'auto')
    })
  }
})
