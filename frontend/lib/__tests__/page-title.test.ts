/**
 * PRD-315 8.1 — what names a page (../page-title.ts): the menu, a Settings section, a theme's own menu, or, for the
 * pages with no row in any of them, the list there; and which titles of the server's stay.
 */
import { describe, expect, it } from 'vitest'

import { MARKETPLACE_TITLE } from '@/lib/marketplace/share-card'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'
import { APP_TITLE, isSharedTitle, pageName, tabTitle } from '@/lib/page-title'
import type { PagePlace } from '@/lib/page-title'
import { SETTINGS_SECTIONS, settingsSectionHref } from '@/lib/settings/sections'

const nameOf = (pathname: string, place: Partial<PagePlace> = {}) =>
  pageName({ pathname, tab: null, menu: CORE_MENU, themeNav: [], ...place })

describe('the name of a page', () => {
  it.each(SETTINGS_SECTIONS.map((section) => [section.id, section.label] as const))(
    'the Settings section %s is %s, with or without a menu',
    (id, label) => {
      expect(nameOf(settingsSectionHref(id))).toBe(label)
      expect(nameOf(settingsSectionHref(id), { menu: null })).toBe(label)
    },
  )

  it('Settings itself, and an address in it that names no section, go by the menu', () => {
    expect(nameOf('/settings')).toBe('Settings')
    expect(nameOf('/settings/nothing-here')).toBe('Settings')
  })

  it.each([
    ['/agents/new', 'New agent'],
    ['/admin/themes', 'Theme Review Queue'],
    ['/admin/plugins', 'Plugin Approval Queue'],
    ['/marketplace/widgets', 'Widget Marketplace'],
  ])('%s, with no row in the menu, is %s', (pathname, name) => {
    expect(nameOf(pathname)).toBe(name)
  })

  it("a theme's own page goes by the theme's menu, the closest address first; core's pages never do", () => {
    const themeNav = [
      { id: 'home', label: 'Home', path: '/' },
      { id: 'looks', label: 'Make it yours', path: '/looks' },
      { id: 'sheet', label: 'Style sheet', path: '/looks/style' },
      { id: 'talk', label: 'Conversations', path: '/x/conversations' },
    ]
    expect(nameOf('/looks', { themeNav })).toBe('Make it yours')
    expect(nameOf('/looks/style', { themeNav })).toBe('Style sheet')
    expect(nameOf('/x/conversations/7', { themeNav })).toBe('Conversations')
    expect(nameOf('/', { themeNav })).toBe('Home')
    expect(nameOf('/tools', { themeNav })).toBe('Tools & Integrations')
    expect(nameOf('/verify', { themeNav })).toBeNull()
  })

  it('is null where nothing names it, or no menu is loaded', () => {
    expect(nameOf('/verify')).toBeNull()
    expect(nameOf('/tools', { menu: null })).toBeNull()
  })
})

describe('the title', () => {
  it("is the name, then the product's, with spaces folded as the browser folds them", () => {
    expect(tabTitle('Tools & Integrations')).toBe('Tools & Integrations · Automatos')
    expect(tabTitle('  Launch\n  plan ')).toBe('Launch plan · Automatos')
  })

  it("takes the place of the server's shared titles only", () => {
    expect([APP_TITLE, MARKETPLACE_TITLE].every(isSharedTitle)).toBe(true)
    expect(isSharedTitle('404: This page could not be found.')).toBe(false)
    expect(isSharedTitle('Arcade · Automatos Marketplace')).toBe(false)
    expect(isSharedTitle('')).toBe(false)
  })
})
