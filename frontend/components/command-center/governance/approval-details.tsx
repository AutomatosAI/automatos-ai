'use client'

/**
 * PRD-315 7.1: "Details" on an approval's card, closed at first. It holds what only somebody looking into the approval
 * needs (its number, what the store calls it, the tool's own name). None of it is in the page until it is asked for.
 */
import { useId, useState } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'
import type { ApprovalFact } from './grant-words'

export function ApprovalDetails({ facts }: { readonly facts: readonly ApprovalFact[] }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  if (facts.length === 0) return null
  return (
    <div className="flex flex-col items-start gap-1.5">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen((was) => !was)}
        className={cn('rounded-sm text-xs text-muted-foreground underline underline-offset-2 hover:text-foreground', FOCUS_RING, TOUCH_TARGET)}
      >
        {open ? 'Hide details' : 'Details'}
      </button>
      {open && (
        <dl id={id} data-testid="approval-details" className="m-0 grid w-full grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 rounded border border-border/70 bg-muted/40 px-2 py-1.5 text-xs">
          {facts.map(({ label, value }) => (
            <div key={label} className="contents">
              <dt className="text-muted-foreground">{label}</dt>
              <dd className="m-0 break-words">{value}</dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  )
}
