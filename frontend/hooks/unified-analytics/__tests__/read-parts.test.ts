/** PRD-315 3.5: a read that failed is told from an answer of nothing, and a page with nothing read says so. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { readParts } from '../read-parts'

const refused = () => Promise.reject(new Error('busy'))

beforeEach(() => { vi.spyOn(console, 'warn').mockImplementation(() => {}) })
afterEach(() => { vi.restoreAllMocks() })

describe('readParts', () => {
  it('gives every answer, and says none failed', async () => {
    const parts = await readParts({ agents: async () => [1], spend: async () => 0 })
    expect(parts).toEqual({ data: { agents: [1], spend: 0 }, failed: { agents: false, spend: false }, someFailed: false })
  })

  it('keeps the answers it has when one read fails, and names the one that did', async () => {
    const parts = await readParts({ agents: async () => [1], spend: refused })
    expect(parts).toEqual({ data: { agents: [1], spend: null }, failed: { agents: false, spend: true }, someFailed: true })
  })

  it('counts a read that throws at once as failed, and still asks for the others', async () => {
    const parts = await readParts({ agents: () => { throw new Error('not there') }, spend: async () => 3 })
    expect(parts.failed).toEqual({ agents: true, spend: false })
    expect(parts.data.spend).toBe(3)
  })

  it('fails as a whole when none answered', async () => {
    await expect(readParts({ agents: refused, spend: refused })).rejects.toThrow('busy')
  })

  it('fails as a whole when the read the page is built on failed', async () => {
    await expect(readParts({ agents: refused, spend: async () => 3 }, 'agents')).rejects.toThrow('busy')
  })
})
