'use client'

/**
 * PRD-293 US-406 — one module in the list, in the list shape: its initial, its name (a link that opens it in
 * place, `?open=<id>`) and version, one line (what needs attention, else its publisher), its state, and for a
 * workspace manager the one action its state offers (PRD-288 §4.5). An editor or viewer sees no action. For a
 * manager, a module with copies whose default is newer is flagged, as the old list did; the opened module shows
 * each copy and Replace with the default.
 */
import Link from 'next/link'

import { FOCUS_RING, StateChip } from '@/components/settings/parts/chips'
import { ModuleAction } from '@/components/settings/modules/module-action'
import { RevokePreviousKey } from '@/components/settings/modules/revoke-previous-key'
import { previousKeyActiveLine } from '@/lib/modules/labels'
import { settingsSectionHref } from '@/lib/settings/sections'
import type { ModuleRow } from '@/lib/modules/types'
import { cn } from '@/lib/utils'

import { OPEN_PARAM, newerDefaultsFlag } from './copy'
import { rowLine } from './module-groups'
import { ModuleStateWord } from './module-state-word'

/** The address that opens this module in place. */
function openModuleHref(id: string): string {
  return settingsSectionHref('modules', { params: { [OPEN_PARAM]: id } })
}

export interface ModuleListRowProps {
  readonly row: ModuleRow
  readonly readOnly: boolean
  readonly onKeyMinted: (secret: string, rotated?: boolean) => void
}

export function ModuleListRow({ row, readOnly, onKeyMinted }: ModuleListRowProps) {
  const newer = row.newer_defaults?.length ?? 0
  const previous = !readOnly ? row.key?.previous : null
  return (
    <li className="flex min-h-[68px] flex-col gap-2 py-3" data-testid={`module-${row.id}`}>
      <div className="flex flex-wrap items-center gap-3.5">
        <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-sm font-semibold text-foreground">
          {row.name.charAt(0).toUpperCase()}
        </span>
        <div className="flex min-w-[10rem] flex-1 flex-col gap-0.5">
          <span className="flex flex-wrap items-baseline gap-2">
            <Link href={openModuleHref(row.id)} className={cn('rounded-sm text-sm font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
              {row.name}
            </Link>
            <span className="text-xs text-muted-foreground">{row.version}</span>
            {!readOnly && newer > 0 && <StateChip tone="info" testId="module-newer-flag">{newerDefaultsFlag(newer)}</StateChip>}
          </span>
          <span className="text-[12.5px] text-muted-foreground" data-testid="module-line">{rowLine(row)}</span>
        </div>
        <ModuleStateWord row={row} />
        {!readOnly && <ModuleAction row={row} onKeyMinted={onKeyMinted} />}
      </div>
      {previous && (
        <div
          className="ml-[50px] flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-muted/40 px-3 py-2 text-xs text-muted-foreground"
          data-testid="module-previous-key"
        >
          <span>{previousKeyActiveLine(previous.prefix, previous.expires_at)}</span>
          <RevokePreviousKey row={row} />
        </div>
      )}
    </li>
  )
}
