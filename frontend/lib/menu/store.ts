/**
 * PRD-288 §9.4 — the menu this page draws, in one small store outside React.
 *
 * MenuLoader (components/layout/menu-loader.tsx), mounted once in the providers, fills it: the
 * menu kept on the device first, then the one the server serves. Studio's sidebar, the classic
 * rail, the classic phone menu and `useCoreNav()` read it through `useMenuState()`, and the
 * theme SDK's `resolveActiveNavId(pathname)` through `getMenuState()`. Neither needs a query
 * client or a provider, so a sidebar rendered on its own and a theme's plain function call both
 * work. Tests set it directly with `showMenu`.
 *
 * The server render and the first client render both see `loading`: the kept menu is read in an
 * effect, after hydration, and a component takes the store's menu only after it has mounted, as a
 * transition (see `useMenuState`).
 */
import { startTransition, useEffect, useState } from 'react'

import type { MenuDocument } from './types'

export type MenuStatus = 'loading' | 'ready' | 'failed'

export interface MenuState {
  /** `ready` with a menu; `loading` before any is known; `failed` when none could be loaded and none is kept. */
  readonly status: MenuStatus
  readonly menu: MenuDocument | null
}

const LOADING: MenuState = Object.freeze({ status: 'loading', menu: null })
const FAILED: MenuState = Object.freeze({ status: 'failed', menu: null })

let current: MenuState = LOADING
let retryHandler: (() => void) | null = null
const listeners = new Set<() => void>()

function publish(next: MenuState): void {
  if (next === current) return
  current = next
  listeners.forEach((listener) => listener())
}

/** The menu state now (for code outside React, such as `resolveActiveNavId`). */
export function getMenuState(): MenuState {
  return current
}

export function subscribeMenu(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** Draws `menu` (a kept one, or the server's). */
export function showMenu(menu: MenuDocument): void {
  if (current.menu === menu) return
  publish(Object.freeze({ status: 'ready', menu }))
}

/** No menu could be loaded. A menu already drawn (a kept one) stays: a failed refresh keeps it. */
export function markMenuFailed(): void {
  if (current.menu !== null) return
  publish(FAILED)
}

/** Back to `loading`, with nothing drawn: another workspace, with no menu kept for it yet. */
export function resetMenu(): void {
  publish(LOADING)
}

/** What "Try again" does; MenuLoader sets it while it is mounted. */
export function setMenuRetry(handler: (() => void) | null): void {
  retryHandler = handler
}

/** Asks for the menu again (the rail's "Try again"). */
export function retryMenu(): void {
  retryHandler?.()
}

/**
 * The menu state, re-read when it changes. Needs no provider.
 *
 * The first render is always `loading`, on the server and in the browser, so the two agree. The
 * store's menu is taken after mount and on every change, inside a transition: a menu arriving is
 * never an urgent update. An urgent one that lands while React is still attaching to the page the
 * server sent (a kept menu is drawn straight after load) makes React rebuild the page in the
 * browser, and that drops the style classes the boot script put on <html>.
 */
export function useMenuState(): MenuState {
  const [state, setState] = useState<MenuState>(LOADING)
  useEffect(() => {
    const take = () => startTransition(() => setState(getMenuState()))
    take()
    return subscribeMenu(take)
  }, [])
  return state
}
