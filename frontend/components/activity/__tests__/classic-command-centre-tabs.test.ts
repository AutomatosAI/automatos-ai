/**
 * PRD-244 (two styles, two tones) — the Classic Command Centre carries the
 * Munder Difflin surfaces (Watchlist · Questions · Governance) in its own
 * style, mounting the same section bodies the Studio shell mounts.
 *
 * PRD-292 §4.1 (US-103, D1): Classic has Studio's seven sections, read from the
 * address like the shell (no `?tab=` state of its own), and its old Feed and
 * History tabs gave way to Activity.
 */
import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

const read = (file: string) => readFileSync(path.resolve(__dirname, '..', file), 'utf8')
const page = read('activity-page.tsx')
const body = read('classic-section-body.tsx')
const row = read('classic-section-row.tsx')

describe('Classic Command Centre sections', () => {
  it('reads its section from the address, as the Studio shell does, and holds no tab of its own', () => {
    expect(page).toContain('useCommandCenterSection()')
    expect(page).not.toContain('FilterTabs')
    expect(page).not.toContain("useState('summary')")
    expect(row).toContain('COMMAND_CENTER_SECTIONS.map(')
    // PRD-292 §4.9 (D8): each section's link keeps the period on screen.
    expect(row).toContain('href={sectionHrefKeepingPeriod(section, period)}')
  })

  it('draws a body for each of the seven sections, Activity in place of Feed and History', () => {
    for (const v of ['board', 'calendar', 'activity', 'watchlist', 'questions', 'governance']) {
      expect(body).toContain(`case '${v}':`)
    }
    expect(body).not.toContain("'feed'")
    expect(body).not.toContain("'history'")
    expect(body).not.toContain('CommandCenterHistory')
  })

  it('mounts the shared section bodies, Governance in its classic variant', () => {
    expect(body).toContain('<WatchlistTab />')
    expect(body).toContain('<QuestionsTab />')
    expect(body).toContain('<GovernanceTab variant="classic" />')
  })

  it("the row's counts are the shell's: one hook for both styles", () => {
    expect(row).toContain("from '@/components/command-center/use-section-counts'")
    expect(read('../command-center/command-center-shell.tsx')).toContain("from './use-section-counts'")
  })

  it('the section bodies carry no Studio class of their own (they must render in either style)', () => {
    const dir = path.resolve(__dirname, '..', '..', 'command-center')
    for (const f of ['questions-tab.tsx', 'question-card.tsx', 'watchlist-tab.tsx']) {
      expect(readFileSync(path.join(dir, f), 'utf8')).not.toMatch(/className="[^"]*\bcc-/)
    }
  })
})
