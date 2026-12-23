/**
 * PRD-291 §4.10 (US-204) — the Knowledge Base sections and their addresses, both ways. The addresses are the ones
 * the served menu's sub-entries point at (lib/menu/README.md), so the page and the menu agree.
 */
import { describe, expect, it } from 'vitest'

import {
  DEFAULT_KB_SECTION,
  KB_SECTIONS,
  KB_SECTION_LABELS,
  KNOWLEDGE_BASE_HREF,
  sectionHref,
  sectionOf,
} from '@/lib/documents/sections'

const ADDRESSES = [
  ['documents', '/documents', 'Documents'],
  ['database', '/documents/database', 'Database'],
  ['codegraph', '/documents/codegraph', 'CodeGraph'],
  ['knowledge-graph', '/documents/knowledge-graph', 'Knowledge Graph'],
  ['memory', '/documents/memory', 'Memory'],
] as const

describe('the Knowledge Base sections', () => {
  it('are the five the menu lists, in its order, Documents first', () => {
    expect([...KB_SECTIONS]).toEqual(ADDRESSES.map(([section]) => section))
    expect(DEFAULT_KB_SECTION).toBe('documents')
    expect(KNOWLEDGE_BASE_HREF).toBe('/documents')
  })

  it.each(ADDRESSES)('%s lives at %s and reads %s', (section, href, label) => {
    expect(sectionHref(section)).toBe(href)
    expect(sectionOf(href)).toBe(section)
    expect(KB_SECTION_LABELS[section]).toBe(label)
  })

  it.each(ADDRESSES)('%s is read back from its own segment', (section, href) => {
    const segment = href.slice(`${KNOWLEDGE_BASE_HREF}/`.length)
    expect(sectionOf(href === KNOWLEDGE_BASE_HREF ? '' : segment)).toBe(section)
  })

  it('names the Knowledge Graph section by its canonical term, never the old business graph value', () => {
    expect(sectionOf('/documents/knowledge-graph')).toBe('knowledge-graph')
    expect(sectionOf('businessgraph')).toBeNull()
    expect(sectionOf('/documents/businessgraph')).toBeNull()
  })

  it('ignores a query, a hash and a trailing slash on a pathname', () => {
    expect(sectionOf('/documents/database?x=1')).toBe('database')
    expect(sectionOf('/documents/memory#top')).toBe('memory')
    expect(sectionOf('/documents/codegraph/')).toBe('codegraph')
    expect(sectionOf('/documents/')).toBe('documents')
  })

  it.each([
    ['an unknown segment', '/documents/nowhere'],
    ['a segment in another case', '/documents/Database'],
    ['a path deeper than a section', '/documents/database/extra'],
    ['the page named as a segment of itself', '/documents/documents'],
    ['another page', '/agents'],
    ['an address that only starts with the same letters', '/documentsx'],
    ['an unknown bare segment', 'nowhere'],
    ['the page name as a bare segment', 'documents'],
  ])('gives null for %s (%s)', (_what, value) => {
    expect(sectionOf(value)).toBeNull()
  })

  it('gives null for no value', () => {
    expect(sectionOf(null)).toBeNull()
    expect(sectionOf(undefined)).toBeNull()
  })
})
