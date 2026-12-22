'use client'

/**
 * PRD-316 §11.5 — adding an approval key, in two clicks: one makes the passkey, the next uses it once and adds it.
 *
 * They are two because some browsers let a page ask for a passkey only straight after a click, once per click. What
 * the passkey signs names this workspace, this person, this key and the time, by the server's clock.
 *
 * What the Executor is told to trust comes from the key this browser made and from the address of this page, never
 * from the server's answer: whoever could change that answer could otherwise write in the customer's configuration.
 * The person is the one thing only the server knows, so it must look like one and nothing else.
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { InstantSave } from '@/components/settings/parts/use-instant-save'
import { useAddApproverKey } from '@/hooks/use-changes'
import type { ApproverKeys } from '@/lib/api/changes'
import { PasskeyProblem, keyIdOf, makePasskey, signWith, statementChallenge } from '@/lib/changes/passkeys'
import type { NewPasskey } from '@/lib/changes/passkeys'
import { isStepUpCancelled, themeErrorMessage } from '@/lib/theme-host/api'

import { ADD_FAILED, ANOTHER_KEY, NAME_NEEDED, NO_PERSON } from './approval-keys-copy'
import type { KeyToTrust } from './approval-keys-copy'

const MS = 1_000
const A_PERSON = /^user:\d+$/

export interface NewApprovalKey {
  readonly made: (NewPasskey & { readonly name: string }) | null
  readonly added: KeyToTrust | null
  readonly save: InstantSave
  make(name: string): Promise<void>
  confirm(): Promise<void>
}

/** A passkey's refusal, and a closed sign-in check, are already words for the person. */
async function inWords<Result>(work: () => Promise<Result>): Promise<Result> {
  try {
    return await work()
  } catch (error) {
    if (error instanceof PasskeyProblem || isStepUpCancelled(error)) throw new DraftRefusal(themeErrorMessage(error))
    throw error
  }
}

/** `readAt` is when the server's answer arrived here, for its clock. */
export function useNewApprovalKey(mine: ApproverKeys, readAt: number): NewApprovalKey {
  const add = useAddApproverKey()
  const save = useInstantSave()
  const [made, setMade] = useState<NewApprovalKey['made']>(null)
  const [added, setAdded] = useState<KeyToTrust | null>(null)

  const make = async (typed: string) => {
    const name = typed.trim()
    await save.run(() => inWords(async () => {
      if (!name) throw new DraftRefusal(NAME_NEEDED)
      setMade({ ...await makePasskey(name, mine.keys.map((key) => key.credential_id)), name })
    }), ADD_FAILED)
  }
  const confirm = async () => {
    if (made === null) return
    await save.run(() => inWords(async () => {
      if (!A_PERSON.test(mine.subject)) throw new DraftRefusal(NO_PERSON)
      const issuedAt = mine.now + Math.max(0, Math.floor((Date.now() - readAt) / MS))
      const { workspace, subject } = mine
      const challenge = await statementChallenge({ workspace, subject, publicKey: made.publicKey, name: made.name, issuedAt })
      const { parts } = await signWith([made.credentialId], challenge)
      const keyid = await keyIdOf(made.publicKey)
      const kept = await add.mutateAsync({
        name: made.name, public_key: made.publicKey, credential_id: made.credentialId, issued_at: issuedAt, ...parts,
      })
      if (kept.keyid !== keyid || kept.public_key !== made.publicKey) throw new DraftRefusal(ANOTHER_KEY)
      setAdded({ keyid, subject, public_key: made.publicKey, site: window.location.origin })
    }), ADD_FAILED)
  }
  return { made, added, save, make, confirm }
}
