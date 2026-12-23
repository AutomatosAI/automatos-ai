/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — whether leaving asks first, as pure functions.
 *
 * With unsaved changes, going anywhere that is not this page asks once: Save, Discard or Stay. What counts as
 * "this page" is the page's own rule (the agent page: the same agent, any of its tabs; Settings: the same
 * section), since a move inside it keeps what is unsaved mounted; a page that shows another thing on the same path
 * by its query names it (`pageKey`), and a move to another name asks too. A link that opens elsewhere (a new tab, a
 * download) or leaves the app (the browser asks itself, `beforeunload`) never asks.
 */

/** True when a move from `fromPath` to `toPath` stays on the same page, so nothing unsaved is lost. */
export type SamePageRule = (fromPath: string, toPath: string) => boolean

/**
 * A page that shows a different thing on the same path by its query (Settings › Prompts opens a prompt at
 * `?prompt=<slug>`) names that thing: a move on the same path to an address with another name leaves the page.
 */
export type PageKeyRule = (address: URL) => string

export interface LeaveCheck {
  readonly dirty: boolean
  /** The path the page is on (`/agents/12/model`). */
  readonly fromPath: string
  /** Where the person is going: a path, a full URL or a relative link. */
  readonly toHref: string
  /** The app's origin, to resolve `toHref` and to tell an in-app link from another site. */
  readonly origin: string
  /** The page's own "same page, do not ask" rule. */
  readonly samePage: SamePageRule
  /** The address the page is on, with its query (`/settings/prompts?prompt=a`); `fromPath` when left out. */
  readonly fromHref?: string
  /** The page's own name for what it shows on one path; left out, a move on the same path never asks. */
  readonly pageKey?: PageKeyRule
}

function resolve(href: string, base: string): URL | null {
  try {
    return new URL(href, base)
  } catch {
    return null
  }
}

/** Whether a move on the same path shows another thing, by the page's key; never without a key. */
function keyChanges(check: LeaveCheck, to: URL): boolean {
  if (!check.pageKey) return false
  const from = resolve(check.fromHref ?? check.fromPath, `${check.origin}${check.fromPath}`)
  return from !== null && check.pageKey(from) !== check.pageKey(to)
}

/** True when the move leaves this page while something is unsaved. */
export function asksBeforeLeaving(check: LeaveCheck): boolean {
  const { dirty, fromPath, toHref, origin, samePage } = check
  if (!dirty) return false
  const to = resolve(toHref, `${origin}${fromPath}`)
  if (!to || to.origin !== origin) return false
  if (to.pathname === fromPath) return keyChanges(check, to)
  return !samePage(fromPath, to.pathname)
}

/** What a click on a link was, as far as leaving goes. */
export interface LinkClick {
  readonly button: number
  readonly metaKey: boolean
  readonly ctrlKey: boolean
  readonly shiftKey: boolean
  readonly altKey: boolean
  /** The link's `target` ('' or '_self' opens in place). */
  readonly target: string
  readonly download: boolean
}

const PRIMARY_BUTTON = 0
const IN_PLACE_TARGETS: ReadonlySet<string> = new Set(['', '_self'])

/** Whether the click replaces this page (a plain left click on a link that opens in place). */
export function opensInPlace(click: LinkClick): boolean {
  if (click.button !== PRIMARY_BUTTON || click.download) return false
  if (click.metaKey || click.ctrlKey || click.shiftKey || click.altKey) return false
  return IN_PLACE_TARGETS.has(click.target)
}
