'use client'

/**
 * Settings → Credentials under step-up. Creating, editing and deleting a credential need a sign-in from the last
 * few minutes in the hosted edition (orchestrator/api/credentials.py `MANAGERS_STEP_UP`); an older one is refused
 * with HTTP 403 and Clerk's reverification hint. Each of those requests goes through `useStepUp`
 * (lib/theme-host/api.ts), so the person is asked to confirm it's them and the request is sent once more, as on the
 * API keys page; the local edition sends it as it is.
 *
 * A confirmation that was closed, that did not satisfy step-up, or that no one can give (a key caller) becomes a
 * `DraftRefusal` with the sentence the API keys page says (`themeErrorMessage`), so the add form, the Details save,
 * a secret's Save and Delete show it as it is. Any other failure is passed on unchanged (Delete reads its 409).
 */
import { useMemo } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { createCredential, deleteCredential, updateCredential } from '@/lib/api/credentials'
import {
  StepUpFailedError, isStepUpCancelled, isStepUpUnavailable, themeErrorMessage, useStepUp, type StepUpAction,
} from '@/lib/theme-host/api'

/** Saves a credential's changed fields (`PUT /api/credentials/{id}`), under step-up. */
export type UpdateCredential = typeof updateCredential

/** A step-up that did not end in a confirmation, as the refusal the section shows; any other error as it was. */
export function stepUpRefusalOf(error: unknown): unknown {
  const stepUpEnded = error instanceof StepUpFailedError || isStepUpCancelled(error) || isStepUpUnavailable(error)
  return stepUpEnded ? new DraftRefusal(themeErrorMessage(error)) : error
}

function sayingWhy<Args extends unknown[], Result>(action: StepUpAction<Args, Result>): StepUpAction<Args, Result> {
  return async (...args: Args) => {
    try {
      return await action(...args)
    } catch (error) {
      throw stepUpRefusalOf(error)
    }
  }
}

/** The Credentials page's requests that change a credential, each through `useStepUp`. */
export function useCredentialRequests() {
  const create = useStepUp(createCredential)
  const update = useStepUp(updateCredential)
  const remove = useStepUp(deleteCredential)
  return useMemo(
    () => ({ create: sayingWhy(create), update: sayingWhy(update), remove: sayingWhy(remove) }),
    [create, update, remove],
  )
}
