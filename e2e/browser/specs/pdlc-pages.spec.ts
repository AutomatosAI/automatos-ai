import { expect, test, type Page } from '@playwright/test'
import { DESKTOP, PHONE } from '../support/page-lengths/open-page'
import { expectNoSidewaysScroll } from '../support/page-lengths/measure'
import { openPdlcPage, PDLC_PAGES } from '../support/pdlc-pages'
import { watchPage } from '../support/watch'

// PRD-321 (@smoke): the pages under /pdlc are for people who do not read code.
//
// 1. Each page, on a desktop and on a phone: one title, no sideways scroll, and none of the engineers' words in sight.
//    What is closed under "Details for engineers" is not in sight.
// 2. When the backend refuses, each page that reads anything says so and offers another try.
// 3. A change that could not be checked leads to the field in its app's settings that puts it right.

/** Words that belong under "Details for engineers". */
const ENGINEERS_WORDS = /\b(baselines?|scorecards?|provenance|digest|attestations?|sandbox(es)?|blueprints?|SHA|commits?|pull requests?|supersede\w*|undefined|NaN)\b/gi
/** Dates and ids as a computer writes them. */
const RAW_VALUES = /\b\d{4}-\d\d-\d\dT[\d:.]+|\b[0-9a-f]{32,}\b/g
const AGAIN = /^(Try again|Retry)$/
const WORKSPACE_PATH = '/api/workspaces/current'
const SIZES = [{ name: 'a desktop', size: DESKTOP }, { name: 'a phone', size: PHONE }] as const

const titles = (page: Page) => page.getByRole('main').getByRole('heading', { level: 1 })

async function wordsInSight(page: Page): Promise<string> {
  return page.getByRole('main').innerText()
}

/** Keeps back which workspace this is, until it is released. */
async function holdWorkspace(page: Page): Promise<{ readonly asked: Promise<unknown>; readonly release: () => void }> {
  let release: () => void = () => undefined
  const released = new Promise<void>((resolve) => { release = resolve })
  await page.route((url) => url.pathname === WORKSPACE_PATH, async (route) => {
    await released
    await route.continue()
  })
  return { asked: page.waitForRequest((request) => new URL(request.url()).pathname === WORKSPACE_PATH), release }
}

test.describe('the pages under /pdlc', () => {
  for (const { name, size } of SIZES) {
    for (const { path, title, shows } of PDLC_PAGES) {
      test(`${path} on ${name} has one title, fits, and is in plain words`, { tag: '@smoke' }, async ({ page }) => {
        const watch = watchPage(page)
        await page.setViewportSize(size)
        const unplanned = await openPdlcPage(page, path)
        await expect(titles(page)).toHaveText([title])
        const main = page.getByRole('main')
        await expect(main.getByText(shows).first()).toBeVisible()
        await expect(main.locator('[aria-label^="Loading"]')).toHaveCount(0)
        await expect(main.getByRole('alert')).toHaveCount(0)
        await expect(main.getByRole('button', { name: AGAIN })).toHaveCount(0)

        expect(unplanned).toEqual([])
        await expectNoSidewaysScroll(page, path)
        const words = await wordsInSight(page)
        expect(words.match(ENGINEERS_WORDS) ?? []).toEqual([])
        expect(words.match(RAW_VALUES) ?? []).toEqual([])
        expect(watch.pageErrors).toEqual([])
      })
    }
  }
})

test.describe('the pages under /pdlc when the backend refuses', () => {
  for (const { path } of PDLC_PAGES) {
    test(`${path} says so, and offers another try`, { tag: '@smoke' }, async ({ page }) => {
      const watch = watchPage(page)
      await openPdlcPage(page, path, { refuse: true })
      const main = page.getByRole('main')
      await expect(main.getByRole('alert').first()).toBeVisible()
      await expect(main.getByRole('button', { name: AGAIN }).first()).toBeVisible()
      await expect(titles(page)).toHaveCount(1)
      expect(watch.pageErrors).toEqual([])
    })
  }
})

test('a change that could not be checked leads to the setting that puts it right', { tag: '@smoke' }, async ({ page }) => {
  await openPdlcPage(page, '/pdlc/changes/run-42')
  await page.getByRole('link', { name: "Open the app's settings" }).click()
  await expect(page).toHaveURL(/\/pdlc\/apps\/app-1$/)
  const command = page.locator('#pdlc-app-check')
  await expect(command).toBeFocused()
  await expect(command).toBeInViewport()
})

test('a link to a setting opens it in a new tab too, and is followed once', { tag: '@smoke' }, async ({ page }) => {
  // A page that is drawn before its workspace is known is drawn a second time, and has then lost what the link asked for.
  const workspace = await holdWorkspace(page)
  const asked: string[] = []
  page.on('request', (request) => asked.push(new URL(request.url()).pathname))
  await openPdlcPage(page, '/pdlc/apps/app-1?settings=results')
  await workspace.asked
  await expect(page.getByRole('main').locator('[aria-label="Loading"]')).toBeVisible()
  expect(asked.filter((path) => path.startsWith('/api/v1/pdlc/'))).toEqual([])
  workspace.release()

  await expect(page.locator('#pdlc-app-junit')).toBeFocused()
  await expect(page).toHaveURL(/\/pdlc\/apps\/app-1$/)
})
