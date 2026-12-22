/**
 * PRD-288 §9.4 — forgetting the menu on sign-out.
 *
 * The last menu a workspace was served is kept in two places: localStorage (`automatos.menu.<id>`,
 * lib/menu/keep.ts) and the react-query cache under `['menu', <id>]`. The menu names modules, so the
 * next person to sign in on this browser must not see the last person's. Every sign-out path calls
 * this one function. Where a path has no query client in reach it passes none: the kept copies and
 * the store are cleared, and the cache goes with the page when that path leaves it.
 */
import type { QueryClient } from '@tanstack/react-query'

import { KEPT_MENU_KEY_PREFIX } from './keep'
import { resetMenu } from './store'

/** The prefix the served menu is fetched under (hooks/use-menu.ts `menuQueryKeys.all`). */
const MENU_QUERY_PREFIX = ['menu'] as const

/** Every `automatos.menu.*` key in localStorage; none when storage is blocked. */
function keptMenuKeys(): string[] {
  const keys: string[] = []
  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)
    if (key !== null && key.startsWith(KEPT_MENU_KEY_PREFIX)) keys.push(key)
  }
  return keys
}

function removeKeptMenus(): void {
  try {
    keptMenuKeys().forEach((key) => window.localStorage.removeItem(key))
  } catch (error) {
    // Blocked storage keeps nothing, so there is nothing to remove.
    console.warn('[menu] the kept menus could not be cleared', error)
  }
}

/** Removes every kept menu, empties the menu store and, given a query client, drops the cached menus. */
export function forgetMenus(queryClient?: QueryClient): void {
  removeKeptMenus()
  resetMenu()
  queryClient?.removeQueries({ queryKey: MENU_QUERY_PREFIX })
}
