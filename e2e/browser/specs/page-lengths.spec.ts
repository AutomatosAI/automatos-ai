import { expect, test, type Locator, type Page } from '@playwright/test'
import { chooseCoreStyle, STUDIO_STYLE } from '../support/hello-theme'
import { EXPIRED_APPROVALS, LIVE_APPROVALS } from '../support/page-lengths/governance'
import { expectNoSidewaysScroll, screensOf, settledScroller, type Size } from '../support/page-lengths/measure'
import { PROVIDER_WITH_NO_KEY } from '../support/page-lengths/models'
import {
  answerShell, AUTO_PAGE, GOVERNANCE_PAGE, LONG_PAGES, MODELS_PAGE, providerAnchor, type LongPage,
} from '../support/page-lengths/pages'
import { followSystemTone, recordLength, takePictures } from '../support/page-lengths/pictures'

// PRD-315 section 6: no page grows back. Each page is opened with a busy workspace's data, its length is
// measured in screens of scrolling, and it fails over its limit. Every page opened is also saved as a
// picture, light and dark, on a desktop and on a phone, whether it passes or not (page-pictures/).

const APP_URL = process.env.E2E_APP_URL ?? 'http://localhost:3000'
const DESKTOP: Size = { width: 1440, height: 900 }
const PHONE: Size = { width: 390, height: 844 }
/** Opening, waiting for the page to stand still and two pictures. */
const PAGE_TIMEOUT_MS = 90_000
/** The buttons that answer an approval or take the answer back (command-center/governance/approvals-inbox.tsx). */
const ACTS_ON_AN_APPROVAL = /^(Grant|Deny|Revoke|Approve|Reject)\b/
/** Between two presses of a list's Show more. */
const SHOW_MORE_GAP_MS = 100

interface Opening {
  readonly size: Size
  /** An address inside the page, such as `#model-limit`. */
  readonly hash?: string
}

/** Opens the page in Studio with its sample data, and waits until its own cards are drawn. */
async function openPage(page: Page, target: LongPage, { size, hash = '' }: Opening): Promise<void> {
  await page.setViewportSize(size)
  await chooseCoreStyle(page, STUDIO_STYLE, APP_URL)
  await followSystemTone(page)
  await answerShell(page)
  await target.giveData(page)
  await page.goto(`${target.path}${hash}`)
  await target.expectDrawn(page)
}

/** The header of a folding card (components/settings/parts/settings-card.tsx): its title, as a button. */
function foldButton(card: Locator): Locator {
  return card.locator('h2 > button[aria-expanded]')
}

test.describe('the length of a page', { tag: '@lengths' }, () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'measured in Chromium only')
  test.describe.configure({ timeout: PAGE_TIMEOUT_MS })

  for (const target of LONG_PAGES) {
    test(`${target.title} is at most ${target.limit} screens long`, async ({ page }) => {
      await openPage(page, target, { size: DESKTOP })
      const screens = screensOf(await settledScroller(page))
      recordLength(target.title, screens, target.limit)
      await takePictures(page, `${target.name}-desktop`, DESKTOP)
      expect(screens, `${target.title} is ${screens.toFixed(2)} screens long`).toBeLessThanOrEqual(target.limit)
    })

    test(`${target.title} has no sideways scroll on a phone`, async ({ page }) => {
      await openPage(page, target, { size: PHONE })
      await settledScroller(page)
      await takePictures(page, `${target.name}-phone`, PHONE)
      await expectNoSidewaysScroll(page, target.title)
    })
  }

  test('Governance shows two approvals to act on, and none of the expired ones can be acted on', async ({ page }) => {
    await openPage(page, GOVERNANCE_PAGE, { size: DESKTOP })
    await expect(page.getByRole('heading', { name: `Pending (${LIVE_APPROVALS})`, exact: true })).toBeVisible()
    const expired = page.getByTestId('expired-approvals')
    const header = foldButton(expired)
    await expect(header).toHaveText(`Expired, ${EXPIRED_APPROVALS}`)
    await expect(header).toHaveAttribute('aria-expanded', 'false')
    await header.click()
    const rows = expired.getByTestId('expired-approval')
    await expect(rows.first()).toBeVisible()
    await settledScroller(page)
    await takePictures(page, 'governance-expired-open-desktop', DESKTOP)

    // The group draws its rows a page at a time: every one is drawn before the buttons are looked for.
    const more = expired.getByRole('button', { name: 'Show more', exact: true })
    await expect(async () => {
      if (await more.isVisible()) await more.click()
      expect(await rows.count()).toBe(EXPIRED_APPROVALS)
    }).toPass({ intervals: [SHOW_MORE_GAP_MS] })
    await expect(expired.getByRole('button', { name: ACTS_ON_AN_APPROVAL })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Grant', exact: true })).toHaveCount(LIVE_APPROVALS)
    await expect(page.getByRole('button', { name: 'Deny', exact: true })).toHaveCount(LIVE_APPROVALS)
  })

  test('a link to a provider with no key opens its card on Models', async ({ page }) => {
    const anchor = `#${providerAnchor(PROVIDER_WITH_NO_KEY)}`
    await openPage(page, MODELS_PAGE, { size: DESKTOP, hash: anchor })
    const card = page.locator(anchor)
    await expect(foldButton(card)).toHaveAttribute('aria-expanded', 'true')
    await expect(card.getByTestId('workspace-key')).toBeVisible()
    await settledScroller(page)
    await expect(foldButton(card)).toBeInViewport()
    await takePictures(page, 'settings-models-linked-desktop', DESKTOP)
  })

  test('a card opened on Auto is still open after a reload', async ({ page }) => {
    await openPage(page, AUTO_PAGE, { size: DESKTOP })
    const opened = foldButton(page.getByTestId('auto-card-thinking'))
    const leftClosed = foldButton(page.getByTestId('auto-card-personality'))
    await expect(opened).toHaveAttribute('aria-expanded', 'false')
    await opened.click()
    await expect(opened).toHaveAttribute('aria-expanded', 'true')

    await page.reload()
    await AUTO_PAGE.expectDrawn(page)
    await expect(opened).toHaveAttribute('aria-expanded', 'true')
    await expect(leftClosed).toHaveAttribute('aria-expanded', 'false')
    await settledScroller(page)
    await takePictures(page, 'settings-auto-one-open-desktop', DESKTOP)
  })
})
