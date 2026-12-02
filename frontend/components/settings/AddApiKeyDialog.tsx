'use client'

/**
 * Add API Key dialog (PRD-54, issue #830).
 *
 * `POST /api/keys` validates the key before trusting it: a bad key still
 * comes back 201, stored `is_active=False`, with the outcome in the
 * response's `validation` field. On a failed validation this dialog shows
 * the provider's own error and stays open, instead of claiming success for
 * a key that was never going to work.
 *
 * The form itself is `ApiKeyForm`, which the model popup's "Add a key" draws too (PRD-287 §4.4).
 * Closing the dialog unmounts the form, so it opens empty next time.
 */
import { useState } from 'react'
import { Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import { ApiKeyForm } from './api-key-form'
import type { ProviderOption } from './api-keys-types'

interface AddApiKeyDialogProps {
  providers: ProviderOption[]
  disabled?: boolean
  /**
   * One provider's "Add key" (Settings → Models, PRD-287 §4.5): the key is for this provider, so no provider
   * select is drawn, and the button is a small outline one named for the provider.
   */
  forProvider?: ProviderOption
  /** The trigger's text when `forProvider` is set. */
  triggerLabel?: string
}

const ADD_API_KEY = 'Add API Key'

export function AddApiKeyDialog({ providers, disabled = false, forProvider, triggerLabel }: AddApiKeyDialogProps) {
  const [dialogOpen, setDialogOpen] = useState(false)
  const title = forProvider ? `Add a key for ${forProvider.label}` : ADD_API_KEY

  return (
    <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
      <DialogTrigger asChild>
        {forProvider ? (
          <Button type="button" variant="outline" size="sm" className="rounded-full" disabled={disabled} aria-label={title}>
            <Plus className="h-3.5 w-3.5 mr-1.5" />
            {triggerLabel ?? ADD_API_KEY}
          </Button>
        ) : (
          <Button disabled={disabled}>
            <Plus className="h-4 w-4 mr-2" />
            {ADD_API_KEY}
          </Button>
        )}
      </DialogTrigger>

      <DialogContent className="sm:max-w-md">
        <ApiKeyForm
          providers={providers}
          fixedProvider={forProvider?.value}
          header={
            <DialogHeader>
              <DialogTitle>{title}</DialogTitle>
              <DialogDescription>
                {forProvider ? 'Paste your key.' : 'Select a provider and paste your key.'} It will be encrypted
                before storage.
              </DialogDescription>
            </DialogHeader>
          }
          onSaved={() => setDialogOpen(false)}
          onCancel={() => setDialogOpen(false)}
        />
      </DialogContent>
    </Dialog>
  )
}
