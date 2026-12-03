/**
 * PRD-261 A-10a — SDK area `navigation`: moving around the app without importing `next/*`.
 * `useHostRouter`, `useHostPathname` and `useHostSearchParams` wrap the App Router's own, `HostLink` is the host's
 * `next/link` (an https href opens in a new tab instead), the hrefs are core's own route
 * builders, and `useCoreNav` is the menu core serves (PRD-288 §9.4, lib/menu), already cut to
 * this caller's edition, role and plan.
 *
 * Every href is checked (internal/href.ts): a path inside the app, or https out of it. A theme
 * that hands the router or a link anything else gets a TypeError, never a navigation.
 */
import { forwardRef, useMemo, type AnchorHTMLAttributes, type ReactNode } from 'react'
import Link from 'next/link'
import { usePathname, useRouter, useSearchParams } from 'next/navigation'

import { resolveActiveChildId, resolveActiveEntryId } from '@/lib/menu/active'
import { getMenuState, useMenuState } from '@/lib/menu/store'

import { EMPTY_CORE_NAV, buildCoreNav, type CoreNav } from './internal/core-nav'
import { assertInternalHref, isExternalHref, isInternalHref } from './internal/href'

export {
  BOARD_HREF,
  CHAT_HREF,
  DELIVERABLES_HREF,
  DELIVERABLE_PARAM,
  LOOKS_HREF,
  LOOK_STYLE_HREF,
  QUESTIONS_HREF,
  chatHref,
  missionHref,
  questionHref,
  ticketHref,
} from '@/lib/ticket-links'
/** The deliverables file explorer's route (A-10c: Play's shelf links to it as its last tab). */
export { EXPLORER_HREF as DELIVERABLE_EXPLORER_HREF } from '@/lib/deliverables/tabs'
export type { CoreNav, CoreNavChild, CoreNavItem } from './internal/core-nav'

export interface HostRouter {
  push(href: string): void
  replace(href: string): void
  back(): void
  refresh(): void
  prefetch(href: string): void
}

/** The query string, read-only: a theme reads its parameters and never edits the router's own. */
export type HostSearchParams = Pick<URLSearchParams, 'get' | 'getAll' | 'has' | 'toString' | 'forEach' | 'keys' | 'values' | 'entries'>

export interface HostLinkProps extends Omit<AnchorHTMLAttributes<HTMLAnchorElement>, 'href' | 'target' | 'rel'> {
  /** A path inside the app, or an https URL (opened in a new tab). */
  readonly href: string
  readonly children?: ReactNode
}

const EXTERNAL_TARGET = '_blank'
const EXTERNAL_REL = 'noopener noreferrer'

/** The App Router, taking only paths inside the app. */
export function useHostRouter(): HostRouter {
  const router = useRouter()
  return useMemo(() => Object.freeze({
    push: (href: string) => {
      assertInternalHref(href)
      router.push(href)
    },
    replace: (href: string) => {
      assertInternalHref(href)
      router.replace(href)
    },
    back: () => router.back(),
    refresh: () => router.refresh(),
    prefetch: (href: string) => {
      assertInternalHref(href)
      router.prefetch(href)
    },
  }), [router])
}

/** The current path, without the query string. */
export function useHostPathname(): string {
  return usePathname() ?? '/'
}

/** The current query string (A-10c: Play's shelf reads its tab from it), as a copy that changes when the URL does. */
export function useHostSearchParams(): HostSearchParams {
  const query = useSearchParams()?.toString() ?? ''
  return useMemo(() => new URLSearchParams(query), [query])
}

/** A link: the host's client-side link for a path, a new tab for https, a TypeError for anything else. */
export const HostLink = forwardRef<HTMLAnchorElement, HostLinkProps>(function HostLink({ href, children, ...rest }, ref) {
  if (isInternalHref(href)) {
    return <Link ref={ref} {...rest} href={href}>{children}</Link>
  }
  if (isExternalHref(href)) {
    return <a ref={ref} {...rest} href={href} target={EXTERNAL_TARGET} rel={EXTERNAL_REL}>{children}</a>
  }
  throw new TypeError(`Automatos theme SDK: HostLink cannot link to "${String(href)}".`)
})

/**
 * The core nav for this caller: the served menu, which core cut to the edition, role and plan.
 * Empty (and frozen) until a menu is known.
 */
export function useCoreNav(): CoreNav {
  const { menu } = useMenuState()
  return useMemo(() => (menu === null ? EMPTY_CORE_NAV : buildCoreNav(menu)), [menu])
}

/** The id of the core nav item `pathname` belongs to, or null (also before a menu is known). */
export function resolveActiveNavId(pathname: string): string | null {
  const { menu } = getMenuState()
  return menu === null ? null : resolveActiveEntryId(menu, pathname)
}

/**
 * SDK 1.8.0 (PRD-291 §4.10): the id of the sub-entry `pathname` belongs to, within the item
 * `resolveActiveNavId` names, or null (that item has no `children`, none matches, or no menu is
 * known yet). The item is drawn as holding the active page; this sub-entry is the active page.
 */
export function resolveActiveNavChildId(pathname: string): string | null {
  const { menu } = getMenuState()
  return menu === null ? null : resolveActiveChildId(menu, pathname)
}
