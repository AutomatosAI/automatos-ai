'use client'

/**
 * PRD-293 US-407 — a stored credential opened in place (`/settings/credentials?open=<id>`), the main column: a link
 * back, its name and state, the Details card (saved with the section's Save) and the Secrets card (each secret
 * saved on its own). The stored values are read once for the non-secret fields; when that read fails nothing is
 * drawn to change, and Retry reads again.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'

import { BackLink } from './back-link'
import { BridgeNoteView } from './bridge-note'
import { DETAIL_FAILED, OPEN_LINE, RETRY } from './copy'
import type { BridgeNote } from './credential-commands'
import { CredentialDetailsCard } from './credential-details-card'
import type { CredentialRow } from './credential-model'
import { CredentialSecretsCard } from './credential-secrets-card'
import { CredentialStateWord } from './credential-state-word'
import { useCredentialEdits } from './use-credential-edits'
import { useCredentialDetail, type CredentialDetail } from './use-credentials'

export interface CredentialOpenProps {
  readonly row: CredentialRow
  readonly readOnly: boolean
}

function Head({ row }: { readonly row: CredentialRow }) {
  return (
    <header className="flex flex-col gap-3.5" data-testid="credential-open-head">
      <BackLink />
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h2 className="m-0 font-serif text-[22px] font-medium leading-tight text-foreground">{row.name}</h2>
          <p className="m-0 max-w-[68ch] text-sm leading-normal text-muted-foreground">{OPEN_LINE}</p>
        </div>
        <CredentialStateWord row={row} />
      </div>
    </header>
  )
}

function OpenReady({ row, detail, readOnly }: CredentialOpenProps & { readonly detail: CredentialDetail }) {
  const edits = useCredentialEdits(row, detail)
  const [secretNote, setSecretNote] = useState<BridgeNote | null>(null)
  const note = secretNote ?? edits.note
  return (
    <>
      <CredentialDetailsCard row={row} detail={detail} edits={edits} readOnly={readOnly} />
      <CredentialSecretsCard row={row} detail={detail} readOnly={readOnly} onNote={setSecretNote} />
      {note && <BridgeNoteView note={note} />}
    </>
  )
}

export function CredentialOpen({ row, readOnly }: CredentialOpenProps) {
  const detail = useCredentialDetail(row.id)
  return (
    <div className="flex flex-col gap-4" data-testid={`credential-open-${row.id}`}>
      <Head row={row} />
      {detail.data && <OpenReady row={row} detail={detail.data} readOnly={readOnly} />}
      {detail.isError && !detail.data && (
        <div role="alert" className="flex flex-col items-start gap-2 rounded-lg border border-border bg-card p-4" data-testid="credential-detail-failed">
          <p className="m-0 text-[13px] leading-normal text-foreground">{DETAIL_FAILED}</p>
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => { void detail.refetch() }}>{RETRY}</Button>
        </div>
      )}
    </div>
  )
}
