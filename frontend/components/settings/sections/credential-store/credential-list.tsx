'use client'

/**
 * PRD-293 US-407 — the list shape of Settings → Credentials: every stored credential with its type, when it was
 * set, its state in words, Test and Delete; a search and an environment filter; the empty list with "Add a
 * credential". A failed read never reaches here: the section frame shows the failed card. A long list shows its first
 * rows, then Show more (PRD-315 1.16); the search and the filter go through every credential.
 */
import { useState } from 'react'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { ShowMore, useFirstRows } from '@/components/settings/parts/show-more'
import type { CredentialType } from '@/lib/api/credentials'

import { ADD_A_CREDENTIAL, LIST_LINE, LIST_TITLE, NEW_VALUE, NOTHING_STORED, NOTHING_STORED_HINT, NO_MATCH } from './copy'
import { CredentialFilters } from './credential-filters'
import { CredentialListRow, openCredentialHref } from './credential-list-row'
import { filterRows, type CredentialRow } from './credential-model'

export interface CredentialListProps {
  readonly rows: readonly CredentialRow[]
  readonly types: readonly CredentialType[]
  readonly readOnly: boolean
}

function EmptyList({ readOnly }: { readonly readOnly: boolean }) {
  return (
    <div className="flex flex-col items-start gap-2 py-5" data-testid="credentials-empty">
      <p className="m-0 text-sm font-medium text-foreground">{NOTHING_STORED}</p>
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{NOTHING_STORED_HINT}</p>
      {!readOnly && (
        <Button asChild className={PART_BUTTON}>
          <Link href={openCredentialHref(NEW_VALUE)}>{ADD_A_CREDENTIAL}</Link>
        </Button>
      )}
    </div>
  )
}

export function CredentialList({ rows, types, readOnly }: CredentialListProps) {
  const [search, setSearch] = useState('')
  const [environment, setEnvironment] = useState('')
  const matching = filterRows(rows, search, environment)
  const list = useFirstRows(matching)
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} testId="credentials-list">
      {rows.length === 0 ? <EmptyList readOnly={readOnly} /> : (
        <>
          <CredentialFilters search={search} environment={environment} onSearch={setSearch} onEnvironment={setEnvironment} />
          {matching.length === 0 && <p className="m-0 py-4 text-[13px] text-muted-foreground" data-testid="credentials-no-match">{NO_MATCH}</p>}
          <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0" aria-label={LIST_TITLE}>
            {list.shown.map((row) => (
              <CredentialListRow key={row.id} row={row} readOnly={readOnly} type={types.find((type) => type.id === row.credential_type_id)} />
            ))}
          </ul>
          <ShowMore list={list} testId="credentials-more" />
        </>
      )}
    </SettingsCard>
  )
}
