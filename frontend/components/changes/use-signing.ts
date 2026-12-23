'use client'

/**
 * PRD-316 §4 step 4 — signing: build the approval for the change on the page, ask the passkey, send both.
 *
 * It takes the change this page read and hashed (`ReadChange`), so there is no way to sign one it did not show.
 */
import { useState } from 'react'
import { toast } from 'sonner'

import { useSignChange } from '@/hooks/use-changes'
import type { ChangeDetail, ChangeSummary, SigningKey, SigningPart } from '@/lib/api/changes'
import { approvalText, challengeOf } from '@/lib/changes/approval'
import type { ReadChange } from '@/lib/changes/approval'
import { PASSKEY_FAILED, PasskeyProblem, signWith } from '@/lib/changes/passkeys'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { SIGNED_DONE, SIGNED_ONE_MORE } from './words'

const MS = 1_000

export interface Signing {
  readonly busy: boolean
  /** Why the last try did not sign the change; null when it did, or before one. */
  readonly problem: string | null
  sign(): Promise<void>
}

async function signedWith(read: ReadChange, terms: SigningPart, keys: readonly SigningKey[], readAt: number) {
  const payload = approvalText(read.hash, terms, (Date.now() - readAt) / MS)
  const used = await signWith(keys.map((key) => key.credential_id), await challengeOf(payload))
  const key = keys.find((one) => one.credential_id === used.credentialId)
  if (!key) throw new PasskeyProblem(PASSKEY_FAILED)
  return { keyid: key.keyid, payload, ...used.parts }
}

const doneWords = (change: ChangeSummary): string => (change.state === 'drafted' ? SIGNED_ONE_MORE : SIGNED_DONE)

/** `readAt` is when the server's answer arrived here: the approval's times count from the server's clock. */
export function useSigning(change: ChangeDetail, read: ReadChange, readAt: number): Signing {
  const send = useSignChange(change.id)
  const [state, setState] = useState<Omit<Signing, 'sign'>>({ busy: false, problem: null })
  const sign = async () => {
    const terms = change.signing
    if (terms === null || state.busy) return
    setState({ busy: true, problem: null })
    try {
      const keys = terms.keys.filter((key) => key.problem === null)
      toast.success(doneWords(await send.mutateAsync(await signedWith(read, terms, keys, readAt))))
      setState({ busy: false, problem: null })
    } catch (error) {
      setState({ busy: false, problem: themeErrorMessage(error) })
    }
  }
  return { ...state, sign }
}
