/**
 * PRD-300 US-210 — a tile's menu holds "How this is made" for everyone, and "Ask Auto about this tile" and "Remove"
 * for a manager, each only when the page gave its handler; with no handler there is no menu button. "Change" is gone:
 * the frame's controls do its work once "Change this dashboard" is on. Opened as a keyboard user opens it (Enter), and
 * each item tells the page which tile it was chosen on.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { HOW_THIS_IS_MADE, REMOVE, tileMenu } from '@/lib/dashboards/labels'
import { ASK_AUTO_ABOUT_TILE } from '@/lib/dashboards/labels-tell-auto'

import { statSample } from '../components-page/sample-components'
import type { TileContextValue } from '../tile-context'
import { menuItemsOf } from '../tile-menu'
import { MANAGER, MEMBER, NOW, drawn, fixClock } from './tile-fixtures'

fixClock()

beforeEach(() => {
  // jsdom has no layout: the app's dropdown measures its trigger.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const LABEL = 'Orders this week'
const TILE_ID = 'sales'

async function openMenu(tile: TileContextValue) {
  drawn(statSample(NOW), tile)
  const region = await screen.findByRole('region', { name: LABEL })
  fireEvent.keyDown(within(region).getByRole('button', { name: tileMenu(LABEL) }), { key: 'Enter' })
  return screen.findByRole('menu')
}

function itemNames(menu: HTMLElement): readonly string[] {
  return within(menu).getAllByRole('menuitem').map((item) => item.textContent ?? '')
}

describe('a tile’s menu', () => {
  it('holds all three items for a manager given every handler, each naming its tile, and no Change', async () => {
    const onHowMade = vi.fn()
    const onAskAuto = vi.fn()
    const onRemoveTile = vi.fn()
    const menu = await openMenu({ ...MANAGER, onHowMade, onAskAuto, onRemoveTile })
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE, ASK_AUTO_ABOUT_TILE, REMOVE])

    fireEvent.click(within(menu).getByRole('menuitem', { name: REMOVE }))
    expect(onRemoveTile).toHaveBeenCalledWith(TILE_ID)
    expect(onHowMade).not.toHaveBeenCalled()
    expect(onAskAuto).not.toHaveBeenCalled()
  })

  it('holds How this is made alone when only that handler is given', async () => {
    const onHowMade = vi.fn()
    const menu = await openMenu({ ...MANAGER, onHowMade })
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE])
    fireEvent.click(within(menu).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    expect(onHowMade).toHaveBeenCalledWith(TILE_ID)
  })

  it('holds Ask Auto alone, then Remove alone, for a manager given only that handler', async () => {
    const onAskAuto = vi.fn()
    const askMenu = await openMenu({ ...MANAGER, onAskAuto })
    expect(itemNames(askMenu)).toEqual([ASK_AUTO_ABOUT_TILE])
    fireEvent.click(within(askMenu).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(onAskAuto).toHaveBeenCalledWith(TILE_ID)
    cleanup()

    const removeMenu = await openMenu({ ...MANAGER, onRemoveTile: vi.fn() })
    expect(itemNames(removeMenu)).toEqual([REMOVE])
  })

  it('gives a manager Ask Auto about this tile, before Remove, and it names its tile to the bar', async () => {
    const onAskAuto = vi.fn()
    const menu = await openMenu({ ...MANAGER, onHowMade: vi.fn(), onAskAuto, onRemoveTile: vi.fn() })
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE, ASK_AUTO_ABOUT_TILE, REMOVE])
    fireEvent.click(within(menu).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(onAskAuto).toHaveBeenCalledWith(TILE_ID)
  })

  it('never gives anyone but a manager Ask Auto', () => {
    expect(menuItemsOf({ ...MEMBER, onAskAuto: vi.fn() }, TILE_ID).askAuto).toBeUndefined()
  })

  it('never gives anyone but a manager Ask Auto or Remove, even with their handlers', async () => {
    const menu = await openMenu({ ...MEMBER, onHowMade: vi.fn(), onAskAuto: vi.fn(), onRemoveTile: vi.fn() })
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE])
  })

  it('draws no menu button when no handler is given', async () => {
    drawn(statSample(NOW), MANAGER)
    const region = await screen.findByRole('region', { name: LABEL })
    expect(within(region).queryByRole('button')).toBeNull()
  })

  it('draws no menu button for anyone else given only Ask Auto and Remove', async () => {
    drawn(statSample(NOW), { ...MEMBER, onAskAuto: vi.fn(), onRemoveTile: vi.fn() })
    const region = await screen.findByRole('region', { name: LABEL })
    expect(within(region).queryByRole('button')).toBeNull()
  })
})

describe('menuItemsOf', () => {
  it('gives no item without a handler, and only How this is made to anyone else', () => {
    expect(menuItemsOf(MANAGER, TILE_ID)).toEqual({ howMade: undefined, askAuto: undefined, remove: undefined })
    const member = menuItemsOf({ ...MEMBER, onHowMade: vi.fn(), onAskAuto: vi.fn(), onRemoveTile: vi.fn() }, TILE_ID)
    expect(member.howMade).toBeTypeOf('function')
    expect(member.askAuto).toBeUndefined()
    expect(member.remove).toBeUndefined()
  })
})
