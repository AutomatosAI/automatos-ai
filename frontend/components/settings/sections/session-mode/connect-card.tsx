'use client'

/**
 * PRD-234 S4 — pairing a computer: the three steps, an optional name for the machine, and "Get a pairing code"
 * (`POST /api/v1/cli-hosts/pairing-codes`). The one-time code is shown once, as the exact command to run, with a
 * copy button; the token it is exchanged for never reaches this page. A refusal is said under the button.
 * Read-only, the steps only. Which way it starts is the section's to say (./use-session-cards.ts).
 */
import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { PART_BUTTON } from '@/components/settings/parts/chips'
import { NOT_SAVED_FALLBACK } from '@/components/settings/parts/parts-copy'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { apiClient } from '@/lib/api-client'
import {
  CODE_FAILED, CODE_LINE, CODE_NOTE, CONNECT_LINE, CONNECT_READ_ONLY_SUMMARY, CONNECT_STEPS, CONNECT_TITLE, COPY_COMMAND, GETTING_CODE,
  GET_CODE, HOST_NAME_LABEL,
} from './copy'
import { CopyLine } from './copy-line'
import type { PairingCode } from './session-mode-state'

const HOSTS_PREFIX = ['cli-hosts'] as const

function PairingResult({ pairing }: { readonly pairing: PairingCode }) {
  return (
    <div className="flex flex-col gap-2 text-[13px]" data-testid="pairing-code">
      <p className="m-0 text-muted-foreground">{CODE_LINE}</p>
      <CopyLine value={pairing.pair_command} label={COPY_COMMAND} testId="pair-command" />
      <p className="m-0 text-xs text-muted-foreground">{CODE_NOTE}</p>
    </div>
  )
}

function PairForm() {
  const client = useQueryClient()
  const [hostName, setHostName] = useState('')
  const [pairing, setPairing] = useState<PairingCode | null>(null)
  const mint = useInstantSave()
  const getCode = () => mint.run(async () => {
    setPairing(await apiClient.post<PairingCode>('/api/v1/cli-hosts/pairing-codes', { name: hostName.trim() || undefined }))
    void client.invalidateQueries({ queryKey: HOSTS_PREFIX })
  })
  const busy = mint.phase === 'saving'
  return (
    <div className="flex flex-col gap-3 pb-4">
      <div className="flex flex-col gap-2 sm:flex-row">
        <Input aria-label={HOST_NAME_LABEL} placeholder={HOST_NAME_LABEL} value={hostName}
          onChange={(event) => setHostName(event.target.value)} className="sm:max-w-xs" />
        <Button type="button" className={PART_BUTTON} disabled={busy} onClick={() => { void getCode() }}>
          {busy ? GETTING_CODE : GET_CODE}
        </Button>
      </div>
      {mint.refused !== null && (
        <p role="alert" className="m-0 text-[12.5px] text-destructive">
          {mint.refused === NOT_SAVED_FALLBACK ? CODE_FAILED : mint.refused}
        </p>
      )}
      {pairing && <PairingResult pairing={pairing} />}
    </div>
  )
}

export interface ConnectCardProps {
  readonly readOnly: boolean
  readonly opening: CardOpening
}

export function ConnectCard({ readOnly, opening }: ConnectCardProps) {
  return (
    <SettingsCard
      title={CONNECT_TITLE} description={CONNECT_LINE} summary={readOnly ? CONNECT_READ_ONLY_SUMMARY : GET_CODE}
      testId="session-connect" {...opening}
    >
      <ol className="m-0 flex list-decimal flex-col gap-1 py-4 pl-5 text-xs text-muted-foreground">
        {CONNECT_STEPS.map((step) => <li key={step}>{step}</li>)}
      </ol>
      {!readOnly && <PairForm />}
    </SettingsCard>
  )
}
