/**
 * PRD-315 8.1 — a page's heading is its label in the menu. The browser tab and ⌘K take the label from the served menu
 * (components/layout/__tests__/one-name.test.tsx walks those two); a heading is written in its page, so this reads it
 * there and holds it to the menu's word.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { AGENT_SECTION_LABELS } from '@/lib/agents/tabs'
import { COMMAND_CENTER_NAME, COMMAND_CENTER_SECTION_LABELS } from '@/lib/command-center/sections'
import { KB_SECTION_LABELS, KNOWLEDGE_BASE_NAME } from '@/lib/documents/sections'
import { menuEntries } from '@/lib/menu/active'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'
import { AGENTS_NAME } from '@/components/agents/roster/roster-copy'
import { TOOLS_TITLE, TOOLS_TITLE_ACCENT } from '@/components/tools/tools-header'

const FRONTEND = path.resolve(__dirname, '..', '..')
const HEADING = /<PageHeader\s+title="([^"]*)"\s+titleAccent="([^"]*)"/

function headingIn(file: string): string {
  const [, title, accent] = HEADING.exec(readFileSync(path.join(FRONTEND, file), 'utf8')) ?? []
  return `${title ?? ''} ${accent ?? ''}`.trim()
}

const entries = menuEntries(CORE_MENU)
const labelOf = (id: string) => entries.find((entry) => entry.id === id)?.label
const childLabelsOf = (id: string) => (entries.find((entry) => entry.id === id)?.children ?? []).map((child) => child.label)

describe('a page with one menu row is headed with its label', () => {
  it.each([
    ['assign', 'components/assignments/assignments-page.tsx'],
    ['deliv', 'app/deliverables/page.tsx'],
    ['market', 'components/marketplace/marketplace-homepage.tsx'],
    ['team', 'components/team/team-management.tsx'],
    ['analytics', 'components/analytics/analytics-page.tsx'],
    ['admin', 'app/admin/workspaces/page.tsx'],
  ])('%s: %s', (id, file) => {
    expect(labelOf(id)).toBeTruthy()
    expect(headingIn(file)).toBe(labelOf(id))
  })

  it('Tools, whose heading its own words build', () => {
    expect(`${TOOLS_TITLE} ${TOOLS_TITLE_ACCENT}`).toBe(labelOf('tools'))
  })
})

describe('a page with sub-pages heads each with its own label, under the name of the whole', () => {
  it.each([
    ['cmd', COMMAND_CENTER_NAME, COMMAND_CENTER_SECTION_LABELS],
    ['agents', AGENTS_NAME, AGENT_SECTION_LABELS],
    ['kb', KNOWLEDGE_BASE_NAME, KB_SECTION_LABELS],
  ] as const)('%s', (id, name, labels) => {
    expect(name).toBe(labelOf(id))
    expect(Object.values(labels)).toEqual(childLabelsOf(id))
  })
})
