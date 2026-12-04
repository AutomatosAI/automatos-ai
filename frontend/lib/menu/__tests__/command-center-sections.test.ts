/**
 * PRD-292 §4.3 (US-104) — Command Centre's seven sections in the browser's menu, read by the one
 * resolver (`active.ts`).
 *
 * - The served menu carries them, in order, each active on its own address, and the entry keeps
 *   its own `href` and `match` (`/command-center`, `/activity`).
 * - By the longest prefix, `/command-center` is Summary, `/command-center/board` is Board (its
 *   `?task_id=` is not part of the path the menus are given: `usePathname()` carries no query), and
 *   an unknown section is Summary. `/activity` belongs to the entry and to no section.
 */
import { describe, expect, it } from 'vitest'

import { activeMenuIds, resolveActiveChildId, resolveActiveEntryId } from '../active'
import { CMD_CHILDREN, CORE_MENU } from './menu-fixture'

/** The path a menu is given for `address`: what `usePathname()` returns there, without the query. */
function pathOf(address: string): string {
  return new URL(address, 'https://app.example').pathname
}

function cmdEntry() {
  return CORE_MENU.sections.flatMap((section) => section.entries).find((entry) => entry.id === 'cmd')
}

describe('PRD-292 §4.3 — Command Centre carries its sections', () => {
  it('serves the seven sections in order, each active on its own address', () => {
    expect(cmdEntry()?.children?.map(({ id, label, href }) => [id, label, href])).toEqual([
      ['cmd/summary', 'Summary', '/command-center'],
      ['cmd/board', 'Board', '/command-center/board'],
      ['cmd/calendar', 'Calendar', '/command-center/calendar'],
      ['cmd/activity', 'Activity', '/command-center/activity'],
      ['cmd/watchlist', 'Watchlist', '/command-center/watchlist'],
      ['cmd/questions', 'Questions', '/command-center/questions'],
      ['cmd/governance', 'Governance', '/command-center/governance'],
    ])
    expect(CMD_CHILDREN.every((child) => child.match.length === 1 && child.match[0] === child.href)).toBe(true)
  })

  it('keeps the entry its own href and match', () => {
    expect(cmdEntry()).toMatchObject({ href: '/command-center', match: ['/command-center', '/activity'] })
  })

  it.each(CMD_CHILDREN.map((child) => [child.href, child.id]))('%s is Command Centre, and within it %s', (href, id) => {
    expect(activeMenuIds(CORE_MENU, href)).toEqual({ entryId: 'cmd', childId: id })
  })
})

describe('PRD-292 §4.3 — the longest match picks the section', () => {
  it.each([
    ['/command-center', 'cmd/summary'],
    ['/command-center/board?task_id=3', 'cmd/board'],
    ['/command-center/nowhere', 'cmd/summary'],
    ['/command-center/boards', 'cmd/summary'],
    ['/command-center/board/extra', 'cmd/board'],
  ])('%s marks %s', (address, childId) => {
    const pathname = pathOf(address)
    expect(resolveActiveEntryId(CORE_MENU, pathname)).toBe('cmd')
    expect(resolveActiveChildId(CORE_MENU, pathname)).toBe(childId)
  })

  it.each(['/activity', '/activity/execution/42'])('%s is Command Centre itself, no section', (pathname) => {
    expect(activeMenuIds(CORE_MENU, pathname)).toEqual({ entryId: 'cmd', childId: null })
  })
})
