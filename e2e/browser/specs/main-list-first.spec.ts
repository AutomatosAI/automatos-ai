import { expect, test } from '@playwright/test'
import { MAIN_LIST_PAGES } from '../support/page-lengths/main-lists'
import { expectNothingUnderAskAuto } from '../support/page-lengths/ask-auto'
import { expectNoSidewaysScroll, settledScroller } from '../support/page-lengths/measure'
import { DESKTOP, openPage, PAGE_TIMEOUT_MS, PHONE } from '../support/page-lengths/open-page'
import { takePictures } from '../support/page-lengths/pictures'

// PRD-315 package 4: the main job comes first. The first item of each page's main list can be seen at
// 1440 x 900 without scrolling, and starts within two screens on a phone. Each page is also saved as a
// picture, light and dark, before it is checked, so a page that fails can be looked at. Fix 4.16: scrolled to its
// end, no page has anything to read or press under the Ask Auto button.

/** This much of the item is inside the window: enough to see what it is. */
const SEEN_SHARE = 0.5
const PHONE_SCREENS = 2

test.describe('the main list of a page', { tag: '@lengths' }, () => {
  test.skip(({ browserName }) => browserName !== 'chromium', 'measured in Chromium only')
  test.describe.configure({ timeout: PAGE_TIMEOUT_MS })

  for (const target of MAIN_LIST_PAGES) {
    test(`${target.title} shows the first of its list without scrolling`, async ({ page }) => {
      await openPage(page, target, { size: DESKTOP })
      await settledScroller(page)
      await takePictures(page, `${target.name}-desktop`, DESKTOP)
      await expect(target.firstItem(page)).toBeInViewport({ ratio: SEEN_SHARE })
      await expectNothingUnderAskAuto(page, target.title)
    })

    test(`${target.title} starts its list within ${PHONE_SCREENS} screens on a phone`, async ({ page }) => {
      await openPage(page, target, { size: PHONE })
      await settledScroller(page)
      await takePictures(page, `${target.name}-phone`, PHONE)
      const box = await target.firstItem(page).boundingBox()
      expect(box, `the first item of ${target.title} is drawn`).not.toBeNull()
      expect(box?.y, `where the list of ${target.title} starts, in pixels`).toBeLessThan(PHONE.height * PHONE_SCREENS)
      await expectNoSidewaysScroll(page, target.title)
      await expectNothingUnderAskAuto(page, target.title)
    })
  }
})
