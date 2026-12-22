'use client'

import type { ReactNode } from 'react'
import { motion } from 'framer-motion'
import { cn } from '@/lib/utils'
import { useIsStudio } from '@/hooks/use-studio-theme'
import {
  PAGE_HEADER_ART_SLOT,
  PAGE_HEADER_MASCOT_SLOT,
  PlacementSlot,
  type PageHeaderPlacementProps,
} from '@/components/theme-host/placement-slot'

export interface PageHeaderProps {
  /** First word(s) of the title — rendered in foreground */
  title: string
  /** Accent word(s) of the title — orange gradient under classic theme,
   *  plain ink under Studio (the gradient-text utility is neutralised). */
  titleAccent: string
  /** Short description below the title. Renders as muted body copy.
   *  Use `lede` instead for the longer-form editorial paragraph under Studio. */
  subtitle?: string
  /** Optional mono uppercase eyebrow above the title.
   *  Studio editorial-first pattern (PRD §1). Skipped if absent. */
  eyebrow?: string
  /** Optional longer-form opening paragraph (1–3 sentences). Replaces
   *  `subtitle` styling with the studio-lede treatment. Studio editorial-first
   *  pattern (PRD §1). Falls through to `subtitle` styling under non-Studio. */
  lede?: ReactNode
  /** Right-aligned action group (typically buttons). */
  actions?: ReactNode
  className?: string
}

/**
 * PageHeader — the editorial-first page lede.
 *
 * Classic style: two-word title with orange gradient on the accent, optional
 * subtitle, optional actions. Existing API preserved.
 *
 * Studio style (PRD-244 D8): the same editorial head the designed pages draw
 * — `cc-headrow` / `cc-head` / `cc-eyebrow` / `cc-h1` / `cc-sub` / `cc-actions`
 * — so every page that uses this primitive is a Studio page in both tones.
 * Nothing crosses between the styles: each branch is its own markup.
 *
 * PRD-261 A-12b: both branches carry the placement slots `page-header.art@1` (before the head)
 * and `page-header.mascot@1` (after it, before the actions). With no theme they draw nothing,
 * so the markup above is exactly what renders.
 */
export function PageHeader({
  title,
  titleAccent,
  subtitle,
  eyebrow,
  lede,
  actions,
  className,
}: PageHeaderProps) {
  const isStudio = useIsStudio()
  const placement: PageHeaderPlacementProps = {
    base: isStudio ? 'studio' : 'classic',
    title,
    titleAccent,
    eyebrow: eyebrow ?? null,
  }

  if (isStudio) {
    const sub = lede ?? subtitle
    return (
      <div className={cn('cc-headrow', className)}>
        <PlacementSlot slot={PAGE_HEADER_ART_SLOT} props={placement} />
        <div className="cc-head">
          {eyebrow && <p className="cc-eyebrow">{eyebrow}</p>}
          <h1 data-testid="page-title" className="cc-h1">
            {title} {titleAccent}
          </h1>
          {sub && <p className="cc-sub">{sub}</p>}
        </div>
        <PlacementSlot slot={PAGE_HEADER_MASCOT_SLOT} props={placement} />
        {actions && <div className="cc-actions">{actions}</div>}
      </div>
    )
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className={cn(
        'flex flex-col sm:flex-row sm:flex-wrap justify-between items-start gap-3',
        className
      )}
    >
      <PlacementSlot slot={PAGE_HEADER_ART_SLOT} props={placement} />
      <div className="flex-1 min-w-0 sm:basis-[320px]">
        {eyebrow && (
          <p
            className="studio-eyebrow mb-1 text-[11px] uppercase tracking-[0.08em] text-muted-foreground font-mono font-semibold"
          >
            {eyebrow}
          </p>
        )}
        <h1
          data-testid="page-title"
          className="text-2xl md:text-3xl font-bold mb-1 md:mb-2"
        >
          {title} <span className="gradient-text">{titleAccent}</span>
        </h1>
        {lede ? (
          <p className="studio-lede max-w-[70ch] text-sm md:text-base text-muted-foreground leading-relaxed">
            {lede}
          </p>
        ) : subtitle ? (
          <p className="text-sm md:text-base text-muted-foreground">{subtitle}</p>
        ) : null}
      </div>
      <PlacementSlot slot={PAGE_HEADER_MASCOT_SLOT} props={placement} />
      {actions && (
        <div className="flex items-center gap-2 md:gap-3 flex-wrap max-w-full">
          {actions}
        </div>
      )}
    </motion.div>
  )
}
