/**
 * PRD-288 §9.4 — how a component takes the menu from the store (`useMenuState`).
 *
 * The first render is `loading` even when the store already draws a menu. A kept menu is put in
 * the store straight after a full page load, and `loading` is what the server rendered, so React
 * attaches to the server's page as it is. The menu is then taken after mount, and again on every
 * change. Before this, a full load with a kept menu made React rebuild the page in the browser,
 * which dropped the style classes the boot script had put on <html>: the menus drew unstyled.
 */
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { resetMenu, showMenu, subscribeMenu, useMenuState, type MenuState } from '../store'
import { CORE_MENU, menuWithModule } from './menu-fixture'

const LOADING: MenuState = { status: 'loading', menu: null }

afterEach(() => {
  act(() => resetMenu())
})

describe('PRD-288 §9.4 — useMenuState', () => {
  it('renders loading first, as the server did, even when the store already draws a menu', () => {
    showMenu(CORE_MENU)
    const seen: MenuState[] = []

    const { result } = renderHook(() => {
      const state = useMenuState()
      seen.push(state)
      return state
    })

    expect(seen[0]).toEqual(LOADING)
    expect(result.current).toEqual({ status: 'ready', menu: CORE_MENU })
  })

  it('stays loading while the store has no menu', () => {
    const { result } = renderHook(() => useMenuState())
    expect(result.current).toEqual(LOADING)
  })

  it('takes every later change of the store', () => {
    const { result } = renderHook(() => useMenuState())
    const withModule = menuWithModule(CORE_MENU)

    act(() => showMenu(CORE_MENU))
    expect(result.current.menu).toBe(CORE_MENU)

    act(() => showMenu(withModule))
    expect(result.current.menu).toBe(withModule)

    act(() => resetMenu())
    expect(result.current).toEqual(LOADING)
  })

  it('stops listening once it is unmounted', () => {
    let listeners = 0
    const counted = subscribeMenu(() => {
      listeners += 1
    })
    const { result, unmount } = renderHook(() => useMenuState())
    unmount()

    act(() => showMenu(CORE_MENU))

    counted()
    expect(listeners).toBe(1)
    expect(result.current).toEqual(LOADING)
  })
})
