'use client'

import Link from 'next/link'
import { Brain, Database, FileText, Network, type LucideIcon } from 'lucide-react'

import { useIsStudio } from '@/hooks/use-studio-theme'
import { useTabStripScroll } from '@/hooks/use-tab-strip-scroll'
import { KB_SECTIONS, KB_SECTION_LABELS, sectionHref, type KbSection } from '@/lib/documents/sections'
import { cn } from '@/lib/utils'

import { SECTION_ROW_LABEL } from './copy'

/** The icons the classic pill row has always drawn beside each section's name. */
const SECTION_ICONS: Readonly<Record<KbSection, LucideIcon>> = {
  documents: FileText,
  database: Database,
  codegraph: Database,
  'knowledge-graph': Network,
  memory: Brain,
}

// The classic pill row's look, as FilterTabs draws it with TabsList and TabsTrigger (components/ui/tabs.tsx), on links.
const CLASSIC_LIST =
  'inline-flex h-10 items-center justify-start md:justify-center rounded-full border border-border/40 bg-secondary/50 p-1 text-muted-foreground backdrop-blur overflow-x-auto scrollbar-hide max-w-full shrink-0'
const CLASSIC_ITEM =
  'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-full border border-transparent px-3 py-1.5 text-sm font-medium transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 min-h-[44px] sm:min-h-0'
const CLASSIC_CURRENT = 'text-foreground font-bold'

interface KnowledgeSectionRowProps {
  /** The section on screen, marked as the current page. */
  readonly current: KbSection
}

/**
 * PRD-291 §4.10 (O2, US-206) — the in-page row of the five sections, each a LINK to its address. The page draws it
 * only where the chrome on screen does not draw the menu's sub-entries (an installed theme whose frame predates SDK
 * 1.8.0), so every section stays reachable. Studio's underline strip, or the classic pill row.
 */
export function KnowledgeSectionRow({ current }: KnowledgeSectionRowProps) {
  const isStudio = useIsStudio()
  const strip = useTabStripScroll<HTMLElement>(current)

  if (isStudio) {
    return (
      <nav className="cc-tabs" aria-label={SECTION_ROW_LABEL} ref={strip}>
        {KB_SECTIONS.map((section) => (
          <Link
            key={section}
            href={sectionHref(section)}
            className={`cc-tab${section === current ? ' active' : ''}`}
            aria-current={section === current ? 'page' : undefined}
          >
            <span>{KB_SECTION_LABELS[section]}</span>
          </Link>
        ))}
      </nav>
    )
  }

  return (
    <nav className={CLASSIC_LIST} aria-label={SECTION_ROW_LABEL}>
      {KB_SECTIONS.map((section) => {
        const Icon = SECTION_ICONS[section]
        return (
          <Link
            key={section}
            href={sectionHref(section)}
            className={cn(CLASSIC_ITEM, section === current && CLASSIC_CURRENT)}
            aria-current={section === current ? 'page' : undefined}
          >
            <Icon className="w-4 h-4" aria-hidden />
            {/* the icon stands in for the name on a phone, as in FilterTabs; a screen reader still reads the name */}
            <span className="sr-only sm:not-sr-only">{KB_SECTION_LABELS[section]}</span>
          </Link>
        )
      })}
    </nav>
  )
}
