/**
 * The Command Center page downloads a section when it is opened. A plain import of one, in either style, would put it
 * back in the page's first download: the board with its drag-and-drop library above all.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const read = (file: string) => readFileSync(path.resolve(__dirname, '../..', file), 'utf8')

const STYLES = [
  ['Studio', 'command-center/command-center-shell.tsx', ['board-tab', 'calendar-tab', 'activity-tab', 'watchlist-tab', 'governance-tab', 'questions-tab']],
  ['Classic', 'activity/classic-section-body.tsx', ['calendar-tab', 'watchlist-tab', 'questions-tab', 'governance-tab', 'activity-feed']],
] as const

describe.each(STYLES)('%s', (_style, file, sections) => {
  const source = read(file)

  it.each(sections)('downloads %s when it is opened', (section) => {
    expect(source).toMatch(new RegExp(`import\\('[^']*/${section}'\\)`))
    expect(source).not.toMatch(new RegExp(`from '[^']*/${section}'`))
  })
})
