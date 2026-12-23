import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

// PRD-221 S13 — source contract: Auto's Read is mounted in BOTH shells.

const read = (p: string) =>
  readFileSync(path.resolve(__dirname, '..', '..', '..', p), 'utf8')

describe('Auto\'s Read mounted in both Command Centre shells', () => {
  it('classic Summary section imports and renders AutosRead', () => {
    // PRD-292: Classic's section bodies moved out of activity-page.tsx into classic-section-body.tsx.
    const src = read('components/activity/classic-section-body.tsx')
    expect(src).toContain('autos-read')
    expect(src).toContain('<AutosRead')
  })

  it('studio summary tab imports and renders AutosRead', () => {
    const src = read('components/command-center/summary-tab.tsx')
    expect(src).toContain('autos-read')
    expect(src).toContain('<AutosRead')
  })
})
