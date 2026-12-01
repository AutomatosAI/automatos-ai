'use client'

/**
 * PRD-286 Wave 2 — the card grid every section of Tools & Integrations draws its apps in, in the
 * grid or the list view (useViewMode('tools')), and the line that heads a section. One column on a
 * phone in both views.
 */
import type { ReactNode } from 'react'
import { AnimatePresence } from 'framer-motion'

import type { ViewMode } from '@/hooks/use-view-mode'

export const GRID_CLASS = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6'
export const LIST_CLASS = 'grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3'

export function AppGrid({ viewMode, children, testId }: { viewMode: ViewMode; children: ReactNode; testId?: string }) {
  return (
    <div data-testid={testId} className={viewMode === 'grid' ? GRID_CLASS : LIST_CLASS}>
      <AnimatePresence>{children}</AnimatePresence>
    </div>
  )
}

/** "Your apps · 4": the section's name and how many it holds. */
export function SectionHeading({ title, count, actions }: { title: string; count?: number; actions?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 flex-wrap">
      <h3 className="text-xl font-semibold">
        {title}
        {typeof count === 'number' && <span className="text-muted-foreground font-normal"> · {count.toLocaleString('en')}</span>}
      </h3>
      {actions}
    </div>
  )
}
