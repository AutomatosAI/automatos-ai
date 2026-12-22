'use client'

/**
 * PRD-293 §4.5, US-303 — the section list below the wide layout.
 * - From 768 to 1279 (the 1024 frame): a button at the top of the section, "Group / Section", that opens the list,
 *   with its search, in a panel.
 * - Below 768 (the 390 frame): a back arrow to the list, which `/settings` shows first on a phone; 44px to touch.
 */
import { useState } from 'react'
import Link from 'next/link'
import { ArrowLeft, ChevronDown } from 'lucide-react'

import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SETTINGS_HREF } from '@/lib/settings/sections'
import type { SettingsGroupView, SettingsSection } from '@/lib/settings/sections'

import { SettingsNavBody } from './settings-nav'
import { BACK_TO_SETTINGS, SECTIONS_LABEL, SWITCH_SECTION } from './settings-copy'
import { SETTINGS_ICONS } from './settings-icons'

export interface SectionSwitcherProps {
  readonly groups: readonly SettingsGroupView[]
  readonly section: SettingsSection
  readonly groupLabel: string
}

export function SectionSwitcher({ groups, section, groupLabel }: SectionSwitcherProps) {
  const [open, setOpen] = useState(false)
  const Icon = SETTINGS_ICONS[section.icon]
  return (
    <div className="hidden px-8 pt-5 md:flex xl:hidden" data-testid="settings-switcher">
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <button
            type="button"
            aria-haspopup="true"
            aria-expanded={open}
            aria-label={`${SWITCH_SECTION}: ${groupLabel} / ${section.label}`}
            className="inline-flex h-10 items-center gap-2.5 rounded-lg border border-border bg-card px-3 text-sm font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="text-muted-foreground">{groupLabel}</span>
            <span className="text-muted-foreground" aria-hidden="true">/</span>
            {section.label}
            <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
          </button>
        </PopoverTrigger>
        <PopoverContent align="start" className="flex max-h-[70vh] w-[300px] flex-col overflow-y-auto p-3">
          <nav aria-label={SECTIONS_LABEL} className="flex flex-col gap-1.5">
            <SettingsNavBody groups={groups} openId={section.id} variant="wide" onOpen={() => setOpen(false)} />
          </nav>
        </PopoverContent>
      </Popover>
    </div>
  )
}

/** The phone's way back to the list. */
export function PhoneBackLink() {
  return (
    <div className="px-4 pt-3 md:hidden" data-testid="settings-phone-back">
      <Link
        href={SETTINGS_HREF}
        className="inline-flex h-11 items-center gap-2 rounded-lg text-[15px] font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <ArrowLeft className="h-4 w-4" aria-hidden="true" />
        {BACK_TO_SETTINGS}
      </Link>
    </div>
  )
}
