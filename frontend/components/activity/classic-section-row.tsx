'use client'

import Link from 'next/link'
import {
  Activity,
  Calendar,
  Columns,
  Eye,
  HelpCircle,
  LayoutDashboard,
  ShieldCheck,
  type LucideIcon,
} from 'lucide-react'

import { sectionHrefKeepingPeriod } from '@/components/command-center/period-href'
import { useSectionCounts } from '@/components/command-center/use-section-counts'
import {
  COMMAND_CENTER_SECTIONS,
  COMMAND_CENTER_SECTION_LABELS,
  type CommandCenterSection,
} from '@/lib/command-center/sections'
import { cn } from '@/lib/utils'

/** The icon the classic pill row draws beside each section's name. */
const SECTION_ICONS: Readonly<Record<CommandCenterSection, LucideIcon>> = {
  summary: LayoutDashboard,
  board: Columns,
  calendar: Calendar,
  activity: Activity,
  watchlist: Eye,
  questions: HelpCircle,
  governance: ShieldCheck,
}

/** The row's name for a screen reader (the Studio row's own). */
const SECTIONS_LABEL = 'Command Center sections'

// The classic pill row's look, as FilterTabs draws it with TabsList and TabsTrigger (components/ui/tabs.tsx), on links.
const CLASSIC_LIST =
  'inline-flex h-10 items-center justify-start md:justify-center rounded-full border border-border/40 bg-secondary/50 p-1 text-muted-foreground backdrop-blur overflow-x-auto scrollbar-hide max-w-full shrink-0'
const CLASSIC_ITEM =
  'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-full border border-transparent px-3 py-1.5 text-sm font-medium transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 min-h-[44px] sm:min-h-0'
const CLASSIC_CURRENT = 'text-foreground font-bold'

/**
 * PRD-292 §4.3 (US-105) — Classic's in-page row of the seven sections (D1), each a LINK to its address
 * (lib/command-center/sections.ts). The page draws it only where the chrome on screen does not draw the menu's
 * sub-entries, so every section stays reachable. The counts are the Studio row's (use-section-counts.ts): Summary's
 * Needs-you total, live watches and open questions, each shown only when there is one. A link to a section the
 * period changes (Summary, Activity) keeps the page's period (§4.9, period-href.ts).
 */
export function ClassicSectionRow({ current, period }: { readonly current: CommandCenterSection; readonly period: string }) {
  const counts = useSectionCounts()
  return (
    <nav className={CLASSIC_LIST} aria-label={SECTIONS_LABEL}>
      {COMMAND_CENTER_SECTIONS.map((section) => {
        const Icon = SECTION_ICONS[section]
        const count = counts[section] ?? 0
        return (
          <Link
            key={section}
            href={sectionHrefKeepingPeriod(section, period)}
            scroll={false}
            className={cn(CLASSIC_ITEM, section === current && CLASSIC_CURRENT)}
            aria-current={section === current ? 'page' : undefined}
          >
            <Icon className="w-4 h-4" aria-hidden />
            {/* the icon stands in for the name on a phone, as in FilterTabs; a screen reader still reads the name */}
            <span className="sr-only sm:not-sr-only">{COMMAND_CENTER_SECTION_LABELS[section]}</span>
            {count > 0 && <span className="text-[10px] opacity-60">({count})</span>}
          </Link>
        )
      })}
    </nav>
  )
}
