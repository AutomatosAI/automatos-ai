/** The console errors a bug report carries: readable, and never in the way of the code that logs them. */
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useCapturedConsoleErrors } from '../console-error-capture'

const realError = console.error
const printed = vi.fn()

beforeEach(() => {
  printed.mockReset()
  console.error = printed
})
afterEach(() => {
  console.error = realError
})

describe('the console errors kept for a bug report', () => {
  it("say an error's message and where it came from", () => {
    const { result, unmount } = renderHook(() => useCapturedConsoleErrors())
    const error = new Error('The list could not be read')
    console.error('Loading failed:', error, { page: 'agents' })

    const [kept] = result.current()
    expect(kept).toContain('Loading failed:')
    expect(kept).toContain('The list could not be read')
    expect(kept).toContain('console-error-capture.test')
    expect(kept).toContain('{"page":"agents"}')
    expect(printed).toHaveBeenCalledWith('Loading failed:', error, { page: 'agents' })
    unmount()
  })

  it.each([
    ['a value that holds itself', () => { const value: Record<string, unknown> = {}; value.self = value; return value }, '[object Object]'],
    ['a BigInt', () => BigInt(42), '42'],
    ['nothing', () => undefined, 'undefined'],
  ])('take %s, and the console still prints it', (_name, make, text) => {
    const { result, unmount } = renderHook(() => useCapturedConsoleErrors())
    const value = make()
    expect(() => console.error(value)).not.toThrow()
    expect(printed).toHaveBeenCalledWith(value)
    expect(result.current()).toEqual([text])
    unmount()
  })

  it('are the last twenty, and the console is itself again when the page goes', () => {
    const { result, unmount } = renderHook(() => useCapturedConsoleErrors())
    Array.from({ length: 25 }, (_, n) => console.error(`error ${n}`))
    expect(result.current()).toHaveLength(20)
    expect(result.current()[19]).toBe('error 24')
    unmount()
    expect(console.error).toBe(printed)
  })
})
