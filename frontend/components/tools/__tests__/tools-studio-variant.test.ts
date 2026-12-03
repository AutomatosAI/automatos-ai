/**
 * PRD-244 W5c — the Tools dashboard's Studio frame: same state, sections and popups; only the frame
 * differs. PRD-286 W2 split the page into small files: this file puts it together, and both frames
 * mount the one set of sections (`{body}`) and popups (`{modals}`).
 */
import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

const src = readFileSync(path.resolve(__dirname, '..', 'tools-dashboard.tsx'), 'utf8')
const CLASSIC = 'return (\n    <div className="space-y-6">'

describe('ToolsDashboard variants', () => {
  it('the Studio frame is the editorial page: head, cc-toolbar, the shared sections and popups, no number strip', () => {
    const studio = src.slice(src.indexOf("if (variant === 'studio')"), src.indexOf(CLASSIC))
    for (const s of ['className="cc-page"', '<StudioToolsHead', 'className="cc-toolbar"', '{body}', '{modals}', '<IntegrationsDisabledCard']) {
      expect(studio, s).toContain(s)
    }
    expect(studio).not.toContain('<ClassicToolsHead')
    expect(studio).not.toContain('Stats')
  })

  it('the Classic frame mounts the same sections and popups, and no number bar', () => {
    const classic = src.slice(src.indexOf(CLASSIC))
    for (const s of ['<ClassicToolsHead', '<ClassicToolbar', '{body}', '{modals}', '<IntegrationsDisabledCard']) {
      expect(classic, s).toContain(s)
    }
    expect(classic).not.toContain('Stats')
    expect(src.match(/<ToolsSections\b/g)).toHaveLength(1) // one set of sections, mounted by both
    expect(src.match(/<ToolDetailsModal\b/g)).toHaveLength(1)
  })

  it('the Studio head draws the Studio primitives, the Classic head the shared PageHeader, and the header file has no stats', () => {
    const header = readFileSync(path.resolve(__dirname, '..', 'tools-header.tsx'), 'utf8')
    const studioHead = header.slice(header.indexOf('export function StudioToolsHead'), header.indexOf('export function ClassicToolsHead'))
    expect(studioHead).toContain('className="cc-h1"')
    expect(studioHead).not.toContain('<PageHeader')
    expect(header.slice(header.indexOf('export function ClassicToolsHead'))).toContain('<PageHeader')
    // `useToolsStats` (the catalogue's size and "Last synced") stays, so the two components are named in full.
    for (const gone of ['cc-stats', 'StatsBar', 'Integration statistics', 'StudioToolsStats', 'ClassicToolsStats']) {
      expect(header, gone).not.toContain(gone)
    }
  })

  it('stays small: the dashboard was split, not grown (AGENTS.md code shape)', () => {
    expect(src.split('\n').length).toBeLessThan(400)
  })
})
