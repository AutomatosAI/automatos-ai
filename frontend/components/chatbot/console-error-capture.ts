'use client'

/**
 * Keeps the page's last console errors for a bug report (bug-report-form.tsx). Each error reaches the console first and
 * unchanged; the text kept of it never throws into the code that logged it.
 */
import { useCallback, useEffect, useRef } from 'react'

/** How many errors a report carries. */
const ERRORS_KEPT = 20

/** The stack, which in some browsers leaves out the message. */
function errorText(error: Error): string {
  const { stack } = error
  if (!stack) return String(error)
  return stack.includes(error.message) ? stack : `${String(error)}\n${stack}`
}

/** What a report says of one logged value. */
export function loggedText(value: unknown): string {
  if (typeof value === 'string') return value
  if (value instanceof Error) return errorText(value)
  if (typeof value === 'bigint') return String(value)
  try {
    return JSON.stringify(value) ?? String(value)
  } catch {
    // Something JSON has no text for: a circular value, such as a DOM node or a request.
    return Object.prototype.toString.call(value)
  }
}

/** Reads the errors logged since the page opened, the newest last. */
export function useCapturedConsoleErrors(): () => string[] {
  const kept = useRef<string[]>([])

  useEffect(() => {
    const original = console.error
    const capture = (...args: unknown[]) => {
      original.apply(console, args)
      kept.current = [...kept.current, args.map(loggedText).join(' ')].slice(-ERRORS_KEPT)
    }
    console.error = capture
    return () => {
      console.error = original
    }
  }, [])

  return useCallback(() => kept.current, [])
}
