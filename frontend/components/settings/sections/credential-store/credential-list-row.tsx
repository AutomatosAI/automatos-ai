'use client'

/**
 * PRD-293 US-407 — one row of the credentials list: the type's logo, the name (a link that opens it in place,
 * `?open=<id>`), one line (type, environment, when it was set and by whom where the read has it, expiry), its
 * state in words and, for a manager, Test and Delete.
 */
import Link from 'next/link'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { setWhenLine } from '@/components/settings/parts/parts-copy'
import { ToolLogo } from '@/components/ui/tool-logo'
import type { CredentialType } from '@/lib/api/credentials'
import { settingsSectionHref } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'

import { OPEN_PARAM, expiresLine, setLine } from './copy'
import { CredentialStateWord } from './credential-state-word'
import { DeleteButton } from './credential-delete'
import { CredentialTest } from './credential-test'
import type { CredentialRow } from './credential-model'

const MARK_SIZE = 36

/** The address that opens a credential, or the add form (`new`), in place. */
export function openCredentialHref(id: string | number): string {
  return settingsSectionHref('credentials', { params: { [OPEN_PARAM]: String(id) } })
}

export function dayOfDate(iso: string): string {
  return setWhenLine(iso, null) ?? iso
}

export function lineOf(row: CredentialRow): string {
  const set = setWhenLine(row.updated_at ?? row.created_at, row.created_by_name)
  const parts = [row.credential_type_display_name, row.environment, set ? setLine(set) : null, row.expires_at ? expiresLine(dayOfDate(row.expires_at)) : null]
  return parts.filter((part): part is string => Boolean(part)).join(' · ')
}

export interface CredentialListRowProps {
  readonly row: CredentialRow
  readonly type: CredentialType | undefined
  readonly readOnly: boolean
}

export function CredentialListRow({ row, type, readOnly }: CredentialListRowProps) {
  return (
    <li className="flex min-h-[68px] flex-wrap items-center gap-3.5 py-3" data-testid={`credential-${row.id}`}>
      <ToolLogo
        logo={type?.logo || undefined} name={row.credential_type_display_name} size={MARK_SIZE}
        fallbackIcon={type?.icon || undefined} showBackground
      />
      <div className="flex min-w-[10rem] flex-1 flex-col gap-0.5">
        <Link href={openCredentialHref(row.id)} className={cn('w-fit rounded-sm text-sm font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
          {row.name}
        </Link>
        <span className="break-words text-[12.5px] text-muted-foreground" data-testid="credential-line">{lineOf(row)}</span>
      </div>
      <CredentialStateWord row={row} />
      {!readOnly && (
        <div className="flex flex-wrap items-start gap-2">
          <CredentialTest id={row.id} />
          <DeleteButton row={row} />
        </div>
      )}
    </li>
  )
}
