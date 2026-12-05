'use client'

/**
 * PRD-293 §4.5, US-303 — the section list: the groups the person has, each under a quiet heading, and a row per
 * section (its icon and name). The open section's row carries `aria-current="page"`; a section the person may only
 * read says "View only". Rows are 34px on a wide screen and 48px on a phone, where each ends in a chevron.
 * A section where something relied on cannot work carries the server's attention mark (US-208,
 * ./use-settings-attention.ts), in every list the page draws.
 */
import { useId } from 'react'
import Link from 'next/link'
import { ChevronRight } from 'lucide-react'

import { cn } from '@/lib/utils'
import type { SettingsAttention } from '@/lib/settings/overview'
import { settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsGroupView, SettingsSectionId, SettingsSectionView } from '@/lib/settings/sections'

import { AttentionMark } from './attention-mark'
import { VIEW_ONLY } from './settings-copy'
import { SETTINGS_ICONS } from './settings-icons'
import { useSettingsAttention } from './use-settings-attention'

export type SectionListVariant = 'wide' | 'phone'

export const GROUP_HEADING_CLASS =
  'm-0 px-2.5 pb-1.5 pt-3.5 font-mono text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground'
export const ROW_FOCUS_CLASS = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

const ROW_SIZE: Readonly<Record<SectionListVariant, string>> = {
  wide: 'h-[34px] gap-2.5 text-[13.5px]',
  phone: 'h-12 gap-3 text-[15px]',
}

interface SectionRowProps {
  readonly view: SettingsSectionView
  readonly open: boolean
  readonly variant: SectionListVariant
  readonly onOpen?: () => void
  /** The server's mark for this section, when something in it cannot work. */
  readonly attention?: SettingsAttention
}

function SectionRow({ view, open, variant, onOpen, attention }: SectionRowProps) {
  const { section, access } = view
  const Icon = SETTINGS_ICONS[section.icon]
  const descriptionId = useId()
  return (
    <Link
      href={settingsSectionHref(section.id)}
      aria-current={open ? 'page' : undefined}
      aria-describedby={attention?.detail ? descriptionId : undefined}
      onClick={onOpen}
      data-testid="settings-section-row"
      data-section={section.id}
      className={cn(
        'flex items-center rounded-lg border px-2.5 text-foreground no-underline',
        ROW_SIZE[variant],
        ROW_FOCUS_CLASS,
        open ? 'border-border bg-secondary font-semibold' : 'border-transparent hover:bg-secondary/50',
      )}
    >
      <Icon className={cn('h-4 w-4 shrink-0', open ? 'text-foreground' : 'text-muted-foreground')} aria-hidden="true" />
      <span className="min-w-0 flex-1 truncate">{section.label}</span>
      {attention && <AttentionMark mark={attention} descriptionId={descriptionId} />}
      {access === 'read' && (
        <span className="shrink-0 text-xs font-normal text-muted-foreground" data-testid="settings-view-only">
          {VIEW_ONLY}
        </span>
      )}
      {variant === 'phone' && <ChevronRight className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />}
    </Link>
  )
}

export interface SectionGroupsProps {
  readonly groups: readonly SettingsGroupView[]
  /** The open section; null on a phone's list, where none is open. */
  readonly openId: SettingsSectionId | null
  readonly variant: SectionListVariant
  /** Called when a row is chosen (the switcher closes on it). */
  readonly onOpen?: () => void
}

export function SectionGroups({ groups, openId, variant, onOpen }: SectionGroupsProps) {
  const attention = useSettingsAttention()
  return (
    <>
      {groups.map((group) => (
        <div key={group.id} data-testid="settings-group" data-group={group.id}>
          <h2 className={GROUP_HEADING_CLASS}>{group.label}</h2>
          <div className="flex flex-col gap-0.5">
            {group.sections.map((view) => (
              <SectionRow
                key={view.section.id}
                view={view}
                open={view.section.id === openId}
                variant={variant}
                onOpen={onOpen}
                attention={attention.get(view.section.id)}
              />
            ))}
          </div>
        </div>
      ))}
    </>
  )
}
