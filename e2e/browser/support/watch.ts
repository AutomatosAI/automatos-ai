import type { Page } from '@playwright/test'
import { THEME_API_ROOT, THEME_SDK_ROOT } from './hello-theme'

// PRD-261 A-01, A-04a: what a page did while a spec watched it: uncaught errors, console errors, and
// every request and response.

const WEBKIT_BROWSER = 'webkit'
const WEBKIT_FETCH_PREFIX = 'Fetch API cannot load '
const WEBKIT_ACCESS_CONTROL_SUFFIX = ' due to access control checks.'
// Playwright's WebKit console-error splitter (`splitErrorMessage`) splits on the first `:`, which
// lands inside `http://` or `https://` and drops `:` plus the first `/`, leaving the scheme in
// `error.name` and `/<host><path> due to access control checks.` in `error.message`.
const WEBKIT_FETCH_SPLIT_NAMES = new Set([`${WEBKIT_FETCH_PREFIX}http`, `${WEBKIT_FETCH_PREFIX}https`])

export interface ResponseSeen {
  readonly url: string
  readonly status: number
}

export interface PageWatch {
  readonly pageErrors: string[]
  readonly consoleErrors: string[]
  readonly requests: string[]
  readonly responses: ResponseSeen[]
}

function parseHttpUrl(value: string): URL | null {
  try {
    const parsed = new URL(value)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed : null
  } catch {
    return null
  }
}

function webkitAccessControlUrl(error: Pick<Error, 'name' | 'message'>): string | null {
  if (!WEBKIT_FETCH_SPLIT_NAMES.has(error.name) || !error.message.startsWith('/')) return null
  const full = `${error.name}:/${error.message}`
  if (!full.endsWith(WEBKIT_ACCESS_CONTROL_SUFFIX)) return null
  const rawUrl = full.slice(WEBKIT_FETCH_PREFIX.length, -WEBKIT_ACCESS_CONTROL_SUFFIX.length)
  return rawUrl.length > 0 && !/\s/.test(rawUrl) ? rawUrl : null
}

/**
 * WebKit reports a Next.js `_rsc` link prefetch cut off by a reload or navigation as a page error
 * (`Fetch API cannot load <url> due to access control checks.`). Leave out only that exact
 * same-origin `_rsc` case in WebKit; every other page error still fails the test.
 */
export function isCutOffWebKitRscError(
  error: Pick<Error, 'name' | 'message'>,
  pageUrl: string,
  browserName: string | undefined,
): boolean {
  if (browserName !== WEBKIT_BROWSER) return false
  const rawUrl = webkitAccessControlUrl(error)
  if (rawUrl === null) return false
  const requestUrl = parseHttpUrl(rawUrl)
  const currentUrl = parseHttpUrl(pageUrl)
  if (requestUrl === null || currentUrl === null) return false
  return requestUrl.origin === currentUrl.origin && Boolean(requestUrl.searchParams.get('_rsc'))
}

/** Starts watching; register it before the first navigation so nothing is missed. */
export function watchPage(page: Page): PageWatch {
  const watch: PageWatch = { pageErrors: [], consoleErrors: [], requests: [], responses: [] }
  const browserName = page.context().browser()?.browserType().name()
  page.on('pageerror', (error) => {
    if (isCutOffWebKitRscError(error, page.url(), browserName)) return
    watch.pageErrors.push(error.message)
  })
  page.on('console', (message) => {
    if (message.type() === 'error') watch.consoleErrors.push(message.text())
  })
  page.on('request', (request) => watch.requests.push(request.url()))
  page.on('response', (response) => watch.responses.push({ url: response.url(), status: response.status() }))
  return watch
}

/** The paths of the requests that reached for a theme: the shims, the active install or a theme's files. */
export function themeRequestPaths(urls: readonly string[]): string[] {
  return urls
    .map((url) => new URL(url).pathname)
    .filter((pathname) => pathname.startsWith(THEME_SDK_ROOT) || pathname.startsWith(THEME_API_ROOT))
}
