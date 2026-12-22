/**
 * PRD-251 S0.6 (D16) — the blocked list as the section reads and writes it: parsed and normalised as the server
 * does (orchestrator/core/composio/deny_list.py), an unreadable value shown as stored, and the list set against
 * the built-in one the install came with.
 */
import { describe, expect, it } from 'vitest'

import {
  addedToBuiltIn,
  builtInMissing,
  denyListEditorText,
  normalizeDeniedActions,
  notActionSlugs,
  parseDeniedActions,
} from '../deny-list'

describe('the blocked list', () => {
  it('parses and normalises like the server', () => {
    expect(parseDeniedActions(null)).toEqual([])
    expect(parseDeniedActions('  ')).toEqual([])
    expect(parseDeniedActions('["A_B"]')).toEqual(['A_B'])
    expect(parseDeniedActions('{"a": 1}')).toBeNull()
    expect(parseDeniedActions('[1]')).toBeNull()
    expect(normalizeDeniedActions('a_b\n A_B \n\nc')).toEqual(['A_B', 'C'])
  })

  it('starts the editor from the stored list, or from an unreadable value as stored', () => {
    expect(denyListEditorText(null)).toBe('')
    expect(denyListEditorText('["A_B","C"]')).toBe('A_B\nC')
    expect(denyListEditorText('{"a": 1}')).toBe('{"a": 1}')
    expect(notActionSlugs(['A_B', 'GMAIL_SEND_EMAIL2', '["A_B"]', 'NOT JSON', 'A,B'])).toEqual(['["A_B"]', 'NOT JSON', 'A,B'])
  })

  it('names the built-in slugs the list lacks and the slugs added to it, whatever the case', () => {
    const builtIn = ['A_B', 'C_D']
    expect(builtInMissing(['a_b', 'E_F'], builtIn)).toEqual(['C_D'])
    expect(addedToBuiltIn(['a_b', 'E_F'], builtIn)).toEqual(['E_F'])
    expect(builtInMissing(null, builtIn)).toEqual(['A_B', 'C_D'])
    expect(addedToBuiltIn(null, builtIn)).toEqual([])
    expect(builtInMissing(['A_B', 'C_D'], builtIn)).toEqual([])
  })
})
