'use client'

/**
 * PRD-315 4.4 — after the Add menu opened a form lower on the page: scrolls to it and puts the cursor in its first
 * field. It runs once the form is drawn, so the block around it is open by then.
 */
import { useCallback, useEffect, useState } from 'react'

/** The forms of the developer blocks, by the id of the frame around each (developer-parts.tsx). */
export const ADD_FORMS = {
  connector: 'add-connector',
  connection: 'add-connection',
  server: 'add-mcp-server',
  datasource: 'add-telemetry-datasource',
} as const

export type AddForm = (typeof ADD_FORMS)[keyof typeof ADD_FORMS]

const FIRST_FIELD = 'input:not([type="hidden"]), select, textarea'

export function useShowForm(): (form: AddForm) => void {
  // A new object for each press, so the same item pressed twice goes to its form twice.
  const [asked, setAsked] = useState<{ readonly form: AddForm } | null>(null)
  useEffect(() => {
    const form = asked ? document.getElementById(asked.form) : null
    if (!form) return
    form.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
    form.querySelector<HTMLElement>(FIRST_FIELD)?.focus({ preventScroll: true })
  }, [asked])
  return useCallback((form: AddForm) => setAsked({ form }), [])
}
