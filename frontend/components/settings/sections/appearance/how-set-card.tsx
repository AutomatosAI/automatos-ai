'use client'

/**
 * PRD-315 8.3 — the side card both Appearance pages end with: how the workspace's choice and a person's own work
 * together, a sentence at a time, and the way to the other page.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { SIDE_TEXT, SectionLink } from '@/components/settings/parts/section-link'
import type { SettingsSectionId } from '@/lib/settings/sections'
import { HOW_TITLE } from './copy'

export interface HowSetCardProps {
  readonly lines: readonly string[]
  /** The other Appearance page. */
  readonly to: SettingsSectionId
  readonly linkText: string
}

export function HowSetCard({ lines, to, linkText }: HowSetCardProps) {
  return (
    <SideCard title={HOW_TITLE} testId="appearance-how-set">
      {lines.map((line) => <p key={line} className={SIDE_TEXT}>{line}</p>)}
      <SectionLink section={to}>{linkText}</SectionLink>
    </SideCard>
  )
}
