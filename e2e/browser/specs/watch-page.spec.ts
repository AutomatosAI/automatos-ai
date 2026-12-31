import { expect, test } from '@playwright/test'
import { isCutOffWebKitRscError, watchPage } from '../support/watch'

// Issue #2168 (@smoke): watchPage leaves out only WebKit's "Fetch API cannot load <url> due to
// access control checks." pageerror for a same-origin Next.js `_rsc` prefetch cut off by a reload,
// and still records every real page error — including errors thrown during a reload and non-`_rsc`
// or cross-origin access-control errors.

const BACKEND_URL = process.env.E2E_BACKEND_URL ?? 'http://localhost:8000'
const TEST_PATH = '/agents'
const RELOAD_ERROR_KEY = '__e2eWatchReloadError'
const RELOAD_ERROR_MESSAGE = 'real error thrown during reload'
const PAGEHIDE_ERROR_MESSAGE = 'real error thrown during pagehide'
const SAME_ORIGIN_RSC_PATH = '/settings?_rsc=watch-page-test'
const SAME_ORIGIN_NON_RSC_PATH = '/api/workspaces/current'
const CROSS_ORIGIN_RSC_URL = `${BACKEND_URL}/settings?_rsc=watch-page-test`

test.describe('watchPage pageerror filtering (#2168)', () => {
  test('still records a real page error thrown during a reload', { tag: '@smoke' }, async ({ page, browserName }) => {
    const watch = watchPage(page)
    await page.addInitScript(
      ({ key, message }) => {
        if (window.sessionStorage.getItem(key) !== '1') return
        window.sessionStorage.removeItem(key)
        throw new Error(message)
      },
      { key: RELOAD_ERROR_KEY, message: RELOAD_ERROR_MESSAGE },
    )

    await page.goto(TEST_PATH)
    await expect(page.locator('html')).toBeVisible()
    await page.evaluate(
      ({ key, message, isWebKit }) => {
        window.sessionStorage.setItem(key, '1')
        if (isWebKit) {
          window.addEventListener('pagehide', () => {
            throw new Error(message)
          })
        }
      },
      { key: RELOAD_ERROR_KEY, message: PAGEHIDE_ERROR_MESSAGE, isWebKit: browserName === 'webkit' },
    )

    await page.reload()
    expect(watch.pageErrors, 'a real error thrown during a reload still fails the watch').toContain(RELOAD_ERROR_MESSAGE)
    if (browserName === 'webkit') {
      expect(watch.pageErrors, 'a real error thrown during WebKit reload teardown still fails the watch').toContain(
        PAGEHIDE_ERROR_MESSAGE,
      )
    }
  })

  test('leaves out only WebKit same-origin _rsc cut-off errors during reload', { tag: '@smoke' }, async ({ page, browserName }) => {
    test.skip(browserName !== 'webkit', 'WebKit-specific reload fetch teardown behaviour')

    const watch = watchPage(page)
    await page.goto(TEST_PATH)
    await expect(page.locator('html')).toBeVisible()

    const originHost = new URL(page.url()).host
    await page.evaluate(
      ({ rscPath, nonRscPath, crossOriginRscUrl }) => {
        window.addEventListener('pagehide', () => {
          fetch(rscPath).catch(() => undefined)
          fetch(nonRscPath).catch(() => undefined)
          fetch(crossOriginRscUrl).catch(() => undefined)
        })
      },
      {
        rscPath: SAME_ORIGIN_RSC_PATH,
        nonRscPath: SAME_ORIGIN_NON_RSC_PATH,
        crossOriginRscUrl: CROSS_ORIGIN_RSC_URL,
      },
    )

    await page.reload()
    expect(watch.pageErrors, 'same-origin _rsc cut-off error is ignored in WebKit').not.toContain(
      `/${originHost}${SAME_ORIGIN_RSC_PATH} due to access control checks.`,
    )
    expect(watch.pageErrors, 'same-origin non-_rsc error is still recorded in WebKit').toContain(
      `/${originHost}${SAME_ORIGIN_NON_RSC_PATH} due to access control checks.`,
    )
    const crossOriginHost = new URL(CROSS_ORIGIN_RSC_URL).host
    expect(watch.pageErrors, 'cross-origin _rsc error is still recorded in WebKit').toContain(
      `/${crossOriginHost}/settings?_rsc=watch-page-test due to access control checks.`,
    )
  })

  test('isCutOffWebKitRscError matches only WebKit, same-origin _rsc, and the exact message', { tag: '@smoke' }, async () => {
    const pageUrl = 'http://localhost:3000/agents'
    const matchingError = {
      name: 'Fetch API cannot load http',
      message: '/localhost:3000/settings?_rsc=JOJBQHRWfpWZxVSv due to access control checks.',
    }

    expect(isCutOffWebKitRscError(matchingError, pageUrl, 'webkit')).toBe(true)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/marketplace?tab=agents&_rsc=abc123 due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(true)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load https',
          message: '/app.example.com/settings?_rsc=abc123 due to access control checks.',
        },
        'https://app.example.com/agents',
        'webkit',
      ),
    ).toBe(true)

    // Non-WebKit browsers never ignore it.
    expect(isCutOffWebKitRscError(matchingError, pageUrl, 'chromium')).toBe(false)
    expect(isCutOffWebKitRscError(matchingError, pageUrl, 'firefox')).toBe(false)
    expect(isCutOffWebKitRscError(matchingError, pageUrl, undefined)).toBe(false)

    // Cross-origin requests are never ignored.
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:8000/settings?_rsc=abc123 due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000.evil.test/settings?_rsc=abc123 due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load https',
          message: '/localhost:3000/settings?_rsc=abc123 due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)

    // Requests without a non-empty `_rsc` query parameter are never ignored.
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/settings due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/settings?_rsc= due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/settings?other=_rsc due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/settings#_rsc=abc123 due to access control checks.',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)

    // Real JS errors or modified messages are never ignored.
    expect(isCutOffWebKitRscError(new Error(matchingError.message), pageUrl, 'webkit')).toBe(false)
    expect(
      isCutOffWebKitRscError(
        new Error('Fetch API cannot load http://localhost:3000/settings?_rsc=abc123 due to access control checks.'),
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(
      isCutOffWebKitRscError(
        {
          name: 'Fetch API cannot load http',
          message: '/localhost:3000/settings?_rsc=abc123 due to access control checks. extra',
        },
        pageUrl,
        'webkit',
      ),
    ).toBe(false)
    expect(isCutOffWebKitRscError(matchingError, 'about:blank', 'webkit')).toBe(false)
  })
})
