'use client'

/**
 * PRD-293 US-406 — one module opened in place (`/settings/modules?open=<id>`), the main column: a link back to
 * the list, the module's name, version and description, its state and the one action its state offers (a
 * workspace manager only), then what its state means here (why it is allowed, the reason a state is false, what
 * still works when read-only, an open install request, a key whose access changed, a version that could not be
 * checked) and, for a manager, each copy with a newer default (PRD-290 US-103).
 */
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { ModuleAction } from '@/components/settings/modules/module-action'
import { ModuleRoomCrews, moduleHasRoomsPart } from '@/components/settings/modules/module-room-crews'
import { NewerDefaults } from '@/components/settings/modules/newer-defaults'
import { settingsSectionHref } from '@/lib/settings/sections'
import type { ModuleRow } from '@/lib/modules/types'
import { cn } from '@/lib/utils'

import {
  BACK_TO_LIST,
  NEWER_DEFAULTS_LINE,
  NEWER_DEFAULTS_TITLE,
  ROOM_CREWS_LINE,
  ROOM_CREWS_TITLE,
  STATE_CARD_LINE,
  STATE_CARD_TITLE,
} from './copy'
import { ModuleNotes } from './module-notes'
import { ModulePackCredentials } from './module-pack-credentials'
import { ModuleStateWord } from './module-state-word'

export interface ModuleOpenProps {
  readonly row: ModuleRow
  readonly readOnly: boolean
  readonly onKeyMinted: (secret: string, rotated?: boolean) => void
}

function ModuleHead({ row, readOnly, onKeyMinted }: ModuleOpenProps) {
  return (
    <header className="flex flex-col gap-3.5" data-testid="module-open-head">
      <Link href={settingsSectionHref('modules')} className={cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
        <ArrowLeft className="h-[15px] w-[15px]" aria-hidden="true" />
        {BACK_TO_LIST}
      </Link>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h2 className="m-0 font-serif text-[22px] font-medium leading-tight text-foreground">
            {row.name} <span className="font-sans text-xs text-muted-foreground">{row.version}</span>
          </h2>
          <p className="m-0 max-w-[68ch] text-sm leading-normal text-muted-foreground">{row.description}</p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          <ModuleStateWord row={row} />
          {!readOnly && <ModuleAction row={row} onKeyMinted={onKeyMinted} />}
        </div>
      </div>
    </header>
  )
}

export function ModuleOpen({ row, readOnly, onKeyMinted }: ModuleOpenProps) {
  const newer = row.newer_defaults ?? []
  const waitingPacks = row.packs_waiting_credential ?? []
  return (
    <div className="flex flex-col gap-4" data-testid={`module-${row.id}`}>
      <ModuleHead row={row} readOnly={readOnly} onKeyMinted={onKeyMinted} />
      <SettingsCard alwaysOpen title={STATE_CARD_TITLE} description={STATE_CARD_LINE} testId="module-state-card">
        <ModuleNotes row={row} />
        {!readOnly && waitingPacks.length > 0 && <ModulePackCredentials packs={waitingPacks} />}
      </SettingsCard>
      {!readOnly && row.state === 'on' && moduleHasRoomsPart(row) && (
        <SettingsCard alwaysOpen title={ROOM_CREWS_TITLE} description={ROOM_CREWS_LINE} testId="module-room-crews-card">
          <ModuleRoomCrews row={row} />
        </SettingsCard>
      )}
      {!readOnly && newer.length > 0 && (
        <SettingsCard alwaysOpen title={NEWER_DEFAULTS_TITLE} description={NEWER_DEFAULTS_LINE} testId="module-newer-card">
          <div className="py-3">
            <NewerDefaults row={row} />
          </div>
        </SettingsCard>
      )}
    </div>
  )
}
