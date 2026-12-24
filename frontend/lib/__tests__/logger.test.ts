/**
 * `@/lib/logger` gives the named `logger` its importers ask for, and writes to the console.
 *
 * Both webpack and vitest try `.js` before `.ts`, so a `lib/logger.js` beside `lib/logger.ts` would be
 * loaded in its place; without a named `logger` in it, every caller would hold `undefined`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { logger } from '@/lib/logger'

const LEVELS = ['debug', 'info', 'warn', 'error'] as const

afterEach(() => {
  vi.restoreAllMocks()
})

describe('the logger', () => {
  it.each(LEVELS)('writes a %s message and its details to the console', (level) => {
    const written = vi.spyOn(console, level).mockImplementation(() => undefined)
    const detail = new Error('refused')

    logger[level]('Failed to refresh documents', detail)

    expect(written).toHaveBeenCalledTimes(1)
    expect(written).toHaveBeenCalledWith(
      expect.stringContaining(`[${level.toUpperCase()}] Failed to refresh documents`),
      detail,
    )
  })
})
