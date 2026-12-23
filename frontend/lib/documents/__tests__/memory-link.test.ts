/** PRD-315 8.2 — where a memory ⌘K found opens: Memory, with the search that found it. */
import { describe, expect, it } from 'vitest'

import { memorySearchHref } from '../memory-link'

describe('memorySearchHref', () => {
  it('is Memory with the search filled in', () => {
    expect(memorySearchHref(' first Monday & after ')).toBe('/documents/memory?q=first%20Monday%20%26%20after')
  })

  it('is Memory itself for a blank search', () => {
    expect(memorySearchHref('  ')).toBe('/documents/memory')
  })
})
