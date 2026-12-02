/**
 * PRD-288 §9.4 — the menu store every menu reads, the copy kept on the device, and the icon map.
 *
 * - The store starts `loading`, draws a menu it is given, and a failure never drops a menu already
 *   drawn (a failed refresh keeps the kept one); "Try again" runs what the loader set.
 * - The kept copy is per workspace; an unreadable or wrong-shaped value reads as nothing kept.
 * - A served icon name maps to its lucide icon; a name the map does not know draws Box.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Box, Bot, BookOpen, Library } from 'lucide-react'

import { DEFAULT_MENU_ICON, menuIcon } from '../icons'
import { keepMenu, keptMenuKey, readActiveWorkspaceId, readKeptMenu } from '../keep'
import { getMenuState, markMenuFailed, resetMenu, retryMenu, setMenuRetry, showMenu, subscribeMenu } from '../store'
import { CORE_MENU, menuWithModule } from './menu-fixture'

afterEach(() => {
  resetMenu()
  setMenuRetry(null)
  window.localStorage.clear()
})

describe('PRD-288 §9.4 — the menu store', () => {
  it('starts loading, with nothing to draw', () => {
    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
  })

  it('draws the menu it is given and tells its readers', () => {
    const listener = vi.fn()
    const unsubscribe = subscribeMenu(listener)
    showMenu(CORE_MENU)
    unsubscribe()
    expect(getMenuState()).toEqual({ status: 'ready', menu: CORE_MENU })
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('says it failed only while no menu is drawn: a failed refresh keeps the menu it has', () => {
    showMenu(CORE_MENU)
    markMenuFailed()
    expect(getMenuState()).toEqual({ status: 'ready', menu: CORE_MENU })
    resetMenu()
    markMenuFailed()
    expect(getMenuState()).toEqual({ status: 'failed', menu: null })
  })

  it('"Try again" runs what the loader set, and nothing once it is cleared', () => {
    const retry = vi.fn()
    setMenuRetry(retry)
    retryMenu()
    setMenuRetry(null)
    retryMenu()
    expect(retry).toHaveBeenCalledTimes(1)
  })
})

describe('PRD-288 §9.4 — the menu kept on the device', () => {
  it('keeps the last menu per workspace and reads it back', () => {
    const withModule = menuWithModule(CORE_MENU)
    keepMenu('ws-1', CORE_MENU)
    keepMenu('ws-2', withModule)
    expect(readKeptMenu('ws-1')).toEqual(CORE_MENU)
    expect(readKeptMenu('ws-2')).toEqual(withModule)
    expect(readKeptMenu('ws-3')).toBeNull()
  })

  it.each([
    ['text that is not JSON', '{not json'],
    ['JSON of the wrong shape', JSON.stringify({ schema: 'automatos-menu/v1', sections: 'all' })],
    ['another schema', JSON.stringify({ ...CORE_MENU, schema: 'automatos-menu/v0' })],
  ])('ignores %s', (_label, raw) => {
    window.localStorage.setItem(keptMenuKey('ws-1'), raw)
    expect(readKeptMenu('ws-1')).toBeNull()
  })

  it('reads the workspace this browser last used, as apiClient does', () => {
    expect(readActiveWorkspaceId()).toBeNull()
    window.localStorage.setItem('last_active_workspace', 'ws-9')
    expect(readActiveWorkspaceId()).toBe('ws-9')
  })
})

describe('PRD-288 §9.4 — the served icon names', () => {
  it("maps core's names to lucide's icons, and draws Box for a name it does not know", () => {
    expect(menuIcon('bot')).toBe(Bot)
    expect(menuIcon('library')).toBe(Library)
    expect(menuIcon('book-open')).toBe(BookOpen)
    expect(menuIcon('example-orbit')).toBe(Box)
    expect(menuIcon('toString')).toBe(Box)
    expect(DEFAULT_MENU_ICON).toBe(Box)
  })
})
