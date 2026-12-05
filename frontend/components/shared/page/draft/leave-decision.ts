/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — whether leaving asks first, as pure functions.
 *
 * With unsaved changes, going anywhere that is not this page asks once: Save, Discard or Stay. What counts as
 * "this page" is the page's own rule (the agent page: the same agent, any of its tabs; Settings: the same
 * section), since a move inside it keeps what is unsaved mounted. A link that opens elsewhere (a new tab, a
 * download) or leaves the app (the browser asks itself, `beforeunload`) never asks.
 */

/** True when a move from `fromPath` to `toPath` stays on the same page, so nothing unsaved is lost. */
export type SamePageRule = (fromPath: string, toPath: string) => boolean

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
}

function resolve(href: string, base: string): URL | null {
  try {
    return new URL(href, base)
  } catch {
    return null
  }
}

/** True when the move leaves this page while something is unsaved. */
export function asksBeforeLeaving({ dirty, fromPath, toHref, origin, samePage }: LeaveCheck): boolean {
  if (!dirty) return false
  const to = resolve(toHref, `${origin}${fromPath}`)
  if (!to || to.origin !== origin) return false
  if (to.pathname === fromPath) return false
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
