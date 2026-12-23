/** PRD-315 6.10: the figures each Knowledge section's slim line says, and the words after them. */
import { describe, expect, it } from 'vitest'

import type { Figure } from '@/components/shared/figure-line'
import { codeFigures, exampleFigures, extractedFigures, folderFigures } from '../section-figures'

const text = (figures: readonly Figure[]) => figures.map(({ value, words }) => `${value} ${words}`)

describe('the figures above a Knowledge section', () => {
  it('add up every project of the code graph, whole and not in thousands', () => {
    const projects = [
      { total_files: 1200, total_symbols: 3400, total_relationships: 900 },
      { total_files: 1, total_symbols: 50, total_relationships: null },
    ]
    expect(text(codeFigures(projects))).toEqual([
      '2 projects', '1,201 files indexed', '3,450 functions and classes', '900 connections between them',
    ])
  })

  it('count one as one', () => {
    expect(text(codeFigures([{ total_files: 1, total_symbols: 1, total_relationships: 1 }]))).toEqual([
      '1 project', '1 file indexed', '1 function or class', '1 connection between them',
    ])
  })

  it('show a kind the server left out as none', () => {
    expect(text(extractedFigures({ total_items: 3, by_type: { table: 3 } }))).toEqual(['3 items', '3 tables', '0 images', '0 formulas'])
    expect(text(extractedFigures({ total_items: 0, by_type: null }))).toEqual(['0 items', '0 tables', '0 images', '0 formulas'])
  })

  it('say how many examples are checked, and how many are not', () => {
    const stats = { total_examples: 12, verified_count: 4, unverified_count: 8, auto_generated_count: 5 }
    expect(text(exampleFigures(stats))).toEqual(['12 examples', '4 golden SQL', '8 unverified', '5 auto-generated'])
  })

  it('mark the files still pending, and only while there are some', () => {
    const synced = { is_synced: true, chunk_count: 30 }
    const waiting = { is_synced: false, chunk_count: 0 }
    const some = folderFigures([synced, synced, waiting])
    expect(text(some)).toEqual(['3 files', '2 synced', '1 pending', '60 chunks'])
    expect(some[2].tone).toBe('text-warning')
    expect(folderFigures([synced])[2]).toMatchObject({ value: '0', tone: undefined })
  })
})
