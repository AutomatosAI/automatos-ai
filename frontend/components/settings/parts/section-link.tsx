'use client'

/**
 * PRD-293 §4.5 — a side card's sentence, and a link from a side card to another Settings section, at its address
 * (`settingsSectionHref`). The two Appearance pages point at each other with it.
 */
import Link from 'next/link'
import type { ReactNode } from 'react'

import { FOCUS_RING } from '@/components/shared/fold/chips'
import { settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsSectionId } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'

/** A sentence in a side card. */
export const SIDE_TEXT = 'm-0 text-[13px] leading-normal text-muted-foreground'

const LINK_CLASS = cn('rounded-sm text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)

export function SectionLink({ section, children }: { readonly section: SettingsSectionId; readonly children: ReactNode }) {
  return <Link href={settingsSectionHref(section)} className={LINK_CLASS}>{children}</Link>
}
