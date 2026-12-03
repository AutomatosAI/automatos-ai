'use client'

/**
 * PRD-287 §4.5 — the Replace dialog: Settings' key form (`ApiKeyForm`) for one provider, whose key goes to
 * `replaceKey` (see `use-replace-key.ts`) instead of being added beside the old one. A new key that fails
 * keeps the dialog open with the provider's words; the old key stays. A new key that passed and has something
 * to say (Auto moved, or still needs a model; agents that still cannot run, PRD-287 R16) shows it in the
 * dialog (`KeyFollowUp`) until "Done".
 */
import { toast } from 'sonner'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { ApiKeyForm } from '../api-key-form'
import type { AddKeyPayload, ApiKeyOut, ProviderOption } from '../api-keys-types'
import { KeyFollowUp } from './agents/key-follow-up'
import { useKeyFollowUp } from './agents/use-key-follow-up'
import { KEY_REPLACED, REPLACE_DESCRIPTION, REPLACE_SUBMIT, newKeyRefused, replaceKeyFor } from './models-copy'
import { useReplaceKey } from './use-replace-key'

export interface ReplaceTarget {
  provider: ProviderOption
  keys: readonly ApiKeyOut[]
}

export interface ReplaceKeyDialogProps {
  target: ReplaceTarget | null
  onClose: () => void
}

export function ReplaceKeyDialog({ target, onClose }: ReplaceKeyDialogProps) {
  const replace = useReplaceKey()
  const followUp = useKeyFollowUp<ApiKeyOut>()
  const close = () => {
    followUp.clear()
    onClose()
  }
  const onKey = (payload: AddKeyPayload) => {
    if (!target) return
    replace.mutate({ payload, oldKeys: target.keys }, {
      onSuccess: (result) => {
        if (!result.replaced) {
          toast.error(newKeyRefused(result.message))
          return
        }
        toast.success(KEY_REPLACED)
        if (!followUp.offer(result.saved)) onClose()
      },
      onError: (error) => toast.error(error.message),
    })
  }
  return (
    <Dialog open={target !== null} onOpenChange={(open) => !open && close()}>
      <DialogContent className="rounded-2xl sm:max-w-md" data-testid="replace-key-dialog">
        {target && followUp.shown && (
          <>
            <DialogHeader>
              <DialogTitle>{replaceKeyFor(target.provider.label)}</DialogTitle>
              <DialogDescription>{KEY_REPLACED}</DialogDescription>
            </DialogHeader>
            <KeyFollowUp answer={followUp.shown} onDone={close} />
          </>
        )}
        {target && !followUp.shown && (
          <ApiKeyForm
            fixedProvider={target.provider.value}
            initialEndpoint={target.keys[0]?.base_url ?? undefined}
            header={
              <DialogHeader>
                <DialogTitle>{replaceKeyFor(target.provider.label)}</DialogTitle>
                <DialogDescription>{REPLACE_DESCRIPTION}</DialogDescription>
              </DialogHeader>
            }
            submit={{ onKey, label: REPLACE_SUBMIT, busy: replace.isLoading }}
            onSaved={close}
            onCancel={close}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}
