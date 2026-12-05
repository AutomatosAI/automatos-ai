'use client'

/**
 * PRD-251 S0.6 (P251-RVW-6), on the section's Save bar — an empty list is saved only after a second, explicit
 * confirmation. The list's save asks (`ask`), the box opens, and the save goes on only once the person confirms;
 * closing the box any other way answers no.
 */
import { useCallback, useRef, useState } from 'react'

export interface ConfirmEmpty {
  readonly open: boolean
  /** Opens the box; true once the person confirms, false when they close it. */
  ask(): Promise<boolean>
  /** The person's answer; the box closes. */
  settle(confirmed: boolean): void
}

export function useConfirmEmpty(): ConfirmEmpty {
  const [open, setOpen] = useState(false)
  const answer = useRef<((confirmed: boolean) => void) | null>(null)
  const ask = useCallback(() => new Promise<boolean>((resolve) => {
    answer.current = resolve
    setOpen(true)
  }), [])
  const settle = useCallback((confirmed: boolean) => {
    answer.current?.(confirmed)
    answer.current = null
    setOpen(false)
  }, [])
  return { open, ask, settle }
}
