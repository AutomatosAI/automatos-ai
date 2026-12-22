'use client'

/**
 * PRD-316 §4 step 4 — the end of a change's card: Sign and approve, or why this person cannot.
 */
import Link from 'next/link'
import { KeyRound, Loader2 } from 'lucide-react'

import { CARD_ACTION_BUTTON, CARD_ACTION_ICON, CardActions } from '@/components/command-center/card-actions'
import { Button } from '@/components/ui/button'
import type { ChangeDetail, SigningKey, SigningPart } from '@/lib/api/changes'
import type { ReadChange } from '@/lib/changes/approval'
import { whyNoPasskeys } from '@/lib/changes/passkeys'
import { visible } from '@/lib/changes/visible'

import { DeclineButton } from './decline-button'
import { useSigning } from './use-signing'
import { ADD_A_KEY, APPROVAL_KEYS_HREF, NO_KEY_FITS, NO_KEY_YET, SEE_YOUR_KEYS, SIGN, SIGNING, whatSigningDoes } from './words'

const LINK = 'font-medium text-foreground underline underline-offset-2'

/** Why none of this person's keys can sign: none yet, or what the Executor would say about each. */
function KeysNeeded({ keys }: { readonly keys: readonly SigningKey[] }) {
  if (keys.length === 0) {
    return <p className="m-0">{NO_KEY_YET} <Link className={LINK} href={APPROVAL_KEYS_HREF}>{ADD_A_KEY}</Link></p>
  }
  return (
    <>
      <p className="m-0">{NO_KEY_FITS}</p>
      <ul className="m-0 list-disc pl-5">{keys.map((key) => <li key={key.keyid}>{`${key.name}: ${key.problem}`}</li>)}</ul>
      <Link className={LINK} href={APPROVAL_KEYS_HREF}>{SEE_YOUR_KEYS}</Link>
    </>
  )
}

function whyNot(signing: SigningPart): string | null {
  return signing.why_not ?? whyNoPasskeys(signing.site)
}

export interface SignBarProps {
  readonly change: ChangeDetail
  readonly signing: SigningPart
  readonly read: ReadChange
  readonly readAt: number
}

export function SignBar({ change, signing, read, readAt }: SignBarProps) {
  const { busy, problem, sign } = useSigning(change, read, readAt)
  const refused = whyNot(signing)
  const fits = signing.keys.some((key) => key.problem === null)
  const may = refused === null && fits
  return (
    <div className="space-y-2 border-t border-border pt-3 text-sm" data-testid="sign-bar">
      {may && <p className="m-0 text-xs text-muted-foreground">{whatSigningDoes(visible(signing.audience))}</p>}
      {refused !== null && <p className="m-0">{refused}</p>}
      {refused === null && !fits && <KeysNeeded keys={signing.keys} />}
      {problem !== null && <p role="alert" className="m-0 text-destructive">{problem}</p>}
      <CardActions>
        <DeclineButton change={change} disabled={busy} />
        {may && (
          <Button size="sm" disabled={busy} onClick={() => void sign()} className={CARD_ACTION_BUTTON}>
            {busy ? <Loader2 className={`${CARD_ACTION_ICON} animate-spin`} /> : <KeyRound className={CARD_ACTION_ICON} />}
            {busy ? SIGNING : SIGN}
          </Button>
        )}
      </CardActions>
    </div>
  )
}
