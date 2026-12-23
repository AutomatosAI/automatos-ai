'use client'

/**
 * PRD-315 4.3, 4.4 — what the developer blocks on `/tools` share inside their folding card: the body with its
 * spacing, the line that says how an action came out, the empty state with the block's Add button, and the frame
 * around a form, which the page's Add menu scrolls to (use-show-form.ts).
 */
import type { ReactNode } from 'react'
import { Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'

export function BlockBody({ children }: { readonly children: ReactNode }) {
  return <div className="min-w-0 space-y-4 py-3">{children}</div>
}

export function StatusLine({ message }: { readonly message: string | null }) {
  if (!message) return null
  return (
    <div role="status" className="rounded-md bg-muted px-3 py-2 text-xs text-foreground">
      {message}
    </div>
  )
}

export interface NoneYetProps {
  readonly text: string
  readonly action: string
  /** Null: the form is open already, or this person may not add one. */
  readonly onAdd: (() => void) | null
}

/** "No MCP servers yet." and the button that adds the first, in the Add menu's words. */
export function NoneYet({ text, action, onAdd }: NoneYetProps) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <p className="m-0 text-[13px] text-muted-foreground">{text}</p>
      {onAdd && (
        <Button type="button" variant="outline" className={cn(OUTLINE_BUTTON, 'gap-1.5')} onClick={onAdd}>
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          {action}
        </Button>
      )}
    </div>
  )
}

export function FormFrame({ id, children }: { readonly id: string; readonly children: ReactNode }) {
  return <div id={id} className="scroll-mt-20">{children}</div>
}

export const LOAD_FAILED_LINE = 'Could not be loaded.'
export const TRY_AGAIN = 'Try again'

/**
 * PRD-318 US-204.5 — Hide a developer block only when the feature is off on this install (404) or
 * the person may not see it (403). A 500 or network error shows "Could not be loaded" + Try again.
 */
export function isHiddenStatus(err: unknown): boolean {
  const status = typeof err === 'object' && err !== null ? (err as { status?: unknown }).status : undefined
  if (typeof status === 'number') return status === 403 || status === 404
  const msg = err instanceof Error ? err.message : ''
  return /\bHTTP (403|404)\b/i.test(msg)
}

export function LoadFailedBlock({
  onRetry,
  message = LOAD_FAILED_LINE,
  testId,
}: {
  readonly onRetry: () => void
  readonly message?: string
  readonly testId?: string
}) {
  return (
    <div role="alert" data-testid={testId} className="flex flex-wrap items-center gap-3">
      <p className="m-0 text-[13px] text-foreground">{message}</p>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onRetry}>
        {TRY_AGAIN}
      </Button>
    </div>
  )
}
