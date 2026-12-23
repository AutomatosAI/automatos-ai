'use client'

/**
 * PRD-293 US-401 (§4.5, the design's Main frame) — a section's head: a small uppercase eyebrow (the group the
 * section is in), the section's name in the heading face at 28px, one line saying what it is for, and at most
 * one action on the right. A notice (the read-only line) sits above them when the caller gives one.
 */
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

export interface SectionHeadProps {
  /** The group, drawn small and uppercase above the name ('Workspace'). */
  readonly eyebrow: string
  /** The section's name ('Auto'). */
  readonly title: string
  /** One line saying what the section is for. */
  readonly lede: string
  /** At most one action, on the right. */
  readonly action?: ReactNode
  /** Drawn above the eyebrow: the read-only line, when the caller's rule says so. */
  readonly notice?: ReactNode
  /** Classes merged onto the head (its padding where it sits). */
  readonly className?: string
  /** `section-head` by default. */
  readonly testId?: string
}

export function SectionHead({ eyebrow, title, lede, action, notice, className, testId = 'section-head' }: SectionHeadProps) {
  return (
    <header className={cn('flex flex-col gap-3.5 px-8 pb-[22px] pt-7', className)} data-testid={testId}>
      {notice}
      <div className="flex items-end justify-between gap-6">
        <div className="flex min-w-0 flex-col gap-1.5">
          <p className="font-mono text-[10.5px] font-semibold uppercase leading-snug tracking-[0.1em] text-muted-foreground">{eyebrow}</p>
          <h1 className="font-serif text-[28px] font-medium leading-[1.15] tracking-[-0.01em] text-foreground">{title}</h1>
          <p className="max-w-[68ch] text-sm leading-normal text-muted-foreground">{lede}</p>
        </div>
        {action && <div className="flex shrink-0 items-center gap-2" data-testid={`${testId}-action`}>{action}</div>}
      </div>
    </header>
  )
}
