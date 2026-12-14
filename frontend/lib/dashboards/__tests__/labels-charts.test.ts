/**
 * PRD-300, more chart kinds — the words of the fifteen kinds: each has its name in the frame, its words for a screen
 * reader and its words in a sentence; the chooser's four groups hold every kind exactly once; how many series a kind
 * takes is said from its rules; a refusal in Edit is in a person's words; a comparison names the new settings rather
 * than "how it shows its figures".
 */
import { describe, expect, it } from 'vitest'

import { CHART_KIND_GROUPS, CHART_KIND_RULES, ruleOf } from '@/lib/a2ui/chart-kinds'
import { CHART_KINDS } from '@/lib/a2ui/limits'
import { CHART_KIND_ALT, CHART_KIND_WORDS, SETTING_WORDS } from '../labels'
import {
  CHART_KIND_GROUP_WORDS,
  CHART_KIND_SAID,
  KIND_KEEPS_GRID,
  KIND_KEEPS_PAIRS,
  KIND_NEEDS_GRID,
  KIND_NEEDS_PAIRS,
  NOT_A_FIGURE_TREND,
  NOT_A_PROGRESS_RING,
  TREND_ASK_AUTO,
  TREND_NEEDS_DATES,
  kindSeries,
  seriesTakes,
} from '../labels-charts'

describe('the words of the chart kinds', () => {
  it('name every kind, distinctly, in the frame, for a screen reader and in a sentence', () => {
    for (const words of [CHART_KIND_WORDS, CHART_KIND_ALT, CHART_KIND_SAID]) {
      expect(Object.keys(words)).toEqual([...CHART_KINDS])
      expect(new Set(Object.values(words)).size).toBe(CHART_KINDS.length)
    }
  })

  it('call the old parts of a whole a divided bar, as "Parts of a whole" now names its group', () => {
    expect(CHART_KIND_WORDS.parts).toBe('Divided bar')
    expect(CHART_KIND_GROUP_WORDS.parts).toBe('Parts of a whole')
  })

  it('offer every kind in exactly one group of the chooser', () => {
    const grouped = CHART_KIND_GROUPS.flatMap((group) => [...group.kinds])
    expect([...grouped].sort()).toEqual([...CHART_KINDS].sort())
    expect(Object.keys(CHART_KIND_GROUP_WORDS)).toEqual(CHART_KIND_GROUPS.map((group) => group.key))
  })

  it('say how many sets of figures a kind shows from its rules, in plain words', () => {
    expect(seriesTakes(ruleOf('pie'))).toBe('one set of figures')
    expect(seriesTakes(ruleOf('radar'))).toBe('1 to 3 sets of figures')
    expect(seriesTakes(ruleOf('bar-line'))).toBe('2 to 5 sets of figures')
    expect(seriesTakes(ruleOf('area-stacked'))).toBe('2 to 5 sets of figures, or one set split into groups')
    expect(CHART_KIND_RULES.every((rule) => seriesTakes(rule).length > 0)).toBe(true)
  })

  it('refuse in Edit with a tile\'s source, never a feed or a shape, and ask Auto where only Auto can help', () => {
    const page = [KIND_NEEDS_PAIRS, KIND_NEEDS_GRID, KIND_KEEPS_PAIRS, KIND_KEEPS_GRID, NOT_A_PROGRESS_RING, NOT_A_FIGURE_TREND,
      TREND_NEEDS_DATES, TREND_ASK_AUTO, kindSeries('pie', ruleOf('pie'), 2)]
    for (const sentence of page) expect(sentence).not.toMatch(/\b(feed|feeds|shape|shapes)\b/i)
    for (const sentence of [KIND_NEEDS_PAIRS, KIND_NEEDS_GRID, KIND_KEEPS_PAIRS, KIND_KEEPS_GRID, TREND_NEEDS_DATES]) {
      expect(sentence).toMatch(/source/)
      expect(sentence).toMatch(/Auto/)
    }
  })

  it('name the new settings in a comparison of two versions', () => {
    expect(SETTING_WORDS.ring).toBe('ring or bar')
    expect(SETTING_WORDS.trend).toBe('trend line')
    expect(SETTING_WORDS.colourEachBar).toBe('colours of its bars')
  })
})
