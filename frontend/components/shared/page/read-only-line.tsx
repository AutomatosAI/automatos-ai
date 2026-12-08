'use client'

/**
 * PRD-291 §4.7, PRD-292 §4.10, shared by PRD-293 US-401 (§4.5) — the one line someone reads at the top of a page
 * they may only read: "You have read-only access.", in an info tint behind normal text, with a lock. When to
 * show it is the caller's rule (the agent page and Command Center: a workspace viewer; Settings: its own).
 */
import type { ReactNode } from 'react'
import { Lock } from 'lucide-react'

import { cn } from '@/lib/utils'
import { READ_ONLY } from './page-copy'

const READ_ONLY_LINE_CLASS =
  'flex items-center gap-2.5 rounded-lg border border-info/40 bg-info/10 px-3.5 py-2.5 text-sm text-foreground'

export interface ReadOnlyLineProps {
  /** `read-only-line` by default. */
  readonly testId?: string
  /** Optional custom copy; defaults to "You have read-only access.". */
  readonly label?: string
  /** Classes merged onto the line (its margin where it sits). */
  readonly className?: string
  /** Drawn after the words, on the same line (a link back, say). */
  readonly children?: ReactNode
}

export function ReadOnlyLine({ testId = 'read-only-line', label = READ_ONLY, className, children }: ReadOnlyLineProps) {
  return (
    <div role="status" data-testid={testId} className={cn(READ_ONLY_LINE_CLASS, className)}>
      <Lock className="h-4 w-4 shrink-0 text-info" aria-hidden="true" />
      {label}
      {children}
    </div>
  )
}
