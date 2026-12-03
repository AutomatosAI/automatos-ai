'use client'

/**
 * PRD-287 §4.5 — the Replace dialog: Settings' key form (`ApiKeyForm`) for one provider, whose key goes to
 * `replaceKey` (see `use-replace-key.ts`) instead of being added beside the old one. A new key that fails
 * keeps the dialog open with the provider's words; the old key stays.
 */
import { toast } from 'sonner'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { ApiKeyForm } from '../api-key-form'
import type { AddKeyPayload, ApiKeyOut, ProviderOption } from '../api-keys-types'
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
  const onKey = (payload: AddKeyPayload) => {
    if (!target) return
    replace.mutate({ payload, oldKeys: target.keys }, {
      onSuccess: (result) => {
        if (!result.replaced) {
          toast.error(newKeyRefused(result.message))
          return
        }
        toast.success(KEY_REPLACED)
        onClose()
      },
      onError: (error) => toast.error(error.message),
    })
  }
  return (
    <Dialog open={target !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="rounded-2xl sm:max-w-md" data-testid="replace-key-dialog">
        {target && (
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
            onSaved={onClose}
            onCancel={onClose}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}
