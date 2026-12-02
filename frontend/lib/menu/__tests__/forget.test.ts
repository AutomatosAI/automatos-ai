/**
 * PRD-288 §9.4 — signing out forgets the kept menus: every `automatos.menu.*` key, the menu store and,
 * given a query client, the cached `['menu']` queries. Nothing else in storage is touched.
 */
import { QueryClient } from '@tanstack/react-query'
import { afterEach, describe, expect, it } from 'vitest'

import { forgetMenus } from '../forget'
import { keepMenu, keptMenuKey, readKeptMenu } from '../keep'
import { getMenuState, resetMenu, showMenu } from '../store'
import { CORE_MENU, menuWithModule } from './menu-fixture'

afterEach(() => {
  resetMenu()
  window.localStorage.clear()
})

describe('forgetMenus', () => {
  it('removes every kept menu, empties the store and leaves other keys alone', () => {
    keepMenu('ws-1', CORE_MENU)
    keepMenu('ws-2', menuWithModule(CORE_MENU))
    window.localStorage.setItem('theme', 'dark')
    showMenu(CORE_MENU)

    forgetMenus()

    expect(window.localStorage.getItem(keptMenuKey('ws-1'))).toBeNull()
    expect(window.localStorage.getItem(keptMenuKey('ws-2'))).toBeNull()
    expect(readKeptMenu('ws-1')).toBeNull()
    expect(window.localStorage.getItem('theme')).toBe('dark')
    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
  })

  it('removes the cached menus of every workspace, and only the menus', () => {
    const client = new QueryClient()
    client.setQueryData(['menu', 'ws-1'], CORE_MENU)
    client.setQueryData(['menu', 'ws-2'], CORE_MENU)
    client.setQueryData(['modules', 'ws-1', 'list'], [])

    forgetMenus(client)

    expect(client.getQueryData(['menu', 'ws-1'])).toBeUndefined()
    expect(client.getQueryData(['menu', 'ws-2'])).toBeUndefined()
    expect(client.getQueryData(['modules', 'ws-1', 'list'])).toEqual([])
  })
})
