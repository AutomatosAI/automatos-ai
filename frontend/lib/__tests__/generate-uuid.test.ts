import { afterEach, describe, expect, it, vi } from 'vitest'

import { generateUUID } from '@/lib/utils'

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('generateUUID', () => {
  it('uses crypto.randomUUID when available in a secure context', () => {
    const fixed = '11111111-2222-4333-8444-555555555555'
    const randomUUID = vi.fn(() => fixed)
    vi.stubGlobal('crypto', { randomUUID })

    expect(generateUUID()).toBe(fixed)
    expect(randomUUID).toHaveBeenCalledTimes(1)
  })

  it('builds a valid UUID v4 via crypto.getRandomValues when crypto.randomUUID is absent', () => {
    const realCrypto = globalThis.crypto
    const getRandomValues = vi.fn((arr: Uint8Array) => realCrypto.getRandomValues(arr))
    vi.stubGlobal('crypto', { getRandomValues })

    const first = generateUUID()
    const second = generateUUID()

    expect(first).toMatch(UUID_V4)
    expect(second).toMatch(UUID_V4)
    expect(first).not.toBe(second)
    expect(getRandomValues).toHaveBeenCalledTimes(2)
  })

  it('sets RFC 4122 version-4 and variant bitmasks deterministically', () => {
    vi.stubGlobal('crypto', { getRandomValues: (arr: Uint8Array) => arr.fill(0x00) })
    expect(generateUUID()).toBe('00000000-0000-4000-8000-000000000000')

    vi.stubGlobal('crypto', { getRandomValues: (arr: Uint8Array) => arr.fill(0xff) })
    expect(generateUUID()).toBe('ffffffff-ffff-4fff-bfff-ffffffffffff')
  })

  it('falls back to a valid UUID v4 when crypto is unavailable or null', () => {
    vi.stubGlobal('crypto', undefined)
    expect(generateUUID()).toMatch(UUID_V4)

    vi.stubGlobal('crypto', null)
    expect(generateUUID()).toMatch(UUID_V4)
  })
})
