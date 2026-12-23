'use client'

import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

/** Shared DOM id for the main landmark target paired with SkipLink. */
export const MAIN_CONTENT_ID = 'main-content'

const DEFAULT_LABEL = 'Skip to main content'

export interface SkipLinkProps {
  /** Element id to jump to (without the leading `#`). Defaults to `main-content`. */
  targetId?: string
  /** Visible text announced when the skip link receives focus. */
  children?: ReactNode
  className?: string
}

/**
 * Visually hidden bypass-blocks anchor (WCAG 2.2 SC 2.4.1 / Technique G1) that
 * reveals itself in a high-contrast surface above sticky headers and scrims when
 * keyboard focus lands on it.
 */
export function SkipLink({
  targetId = MAIN_CONTENT_ID,
  children = DEFAULT_LABEL,
  className,
}: SkipLinkProps) {
  return (
    <a
      href={`#${targetId}`}
      className={cn(
        'sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-[100]',
        'focus:inline-flex focus:items-center focus:px-4 focus:py-2',
        'rounded-md border border-border bg-background text-sm font-medium text-foreground shadow-lg',
        'focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2 focus:ring-offset-background',
        className,
      )}
    >
      {children}
    </a>
  )
}
