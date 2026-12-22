'use client'

/**
 * PRD-301 §4.7 — in place of Studio's look editor while an installed theme is in use: that theme has looks of its
 * own, and this is the way to *Make it yours* (/looks). An address that names the look lands here.
 */
import Link from 'next/link'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { FOCUS_RING } from '@/components/shared/fold/chips'
import { SIDE_TEXT } from '@/components/settings/parts/section-link'
import { APPEARANCE_ANCHORS } from '@/lib/settings/sections'
import { LOOKS_HREF } from '@/lib/ticket-links'
import { cn } from '@/lib/utils'
import { THEME_LOOKS_LINE, THEME_LOOKS_LINK, THEME_LOOKS_TITLE } from './copy'

const LINK_CLASS = cn('rounded-sm text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)

export function ThemeLooksNote() {
  return (
    <SettingsCard alwaysOpen title={THEME_LOOKS_TITLE} id={APPEARANCE_ANCHORS.look} testId="look-theme-note">
      <div className="flex flex-col gap-3 py-3">
        <p className={SIDE_TEXT}>{THEME_LOOKS_LINE}</p>
        <Link href={LOOKS_HREF} className={LINK_CLASS}>{THEME_LOOKS_LINK}</Link>
      </div>
    </SettingsCard>
  )
}
