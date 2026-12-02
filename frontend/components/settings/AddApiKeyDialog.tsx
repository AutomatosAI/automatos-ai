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
}

export function AddApiKeyDialog({ providers, disabled = false }: AddApiKeyDialogProps) {
  const [dialogOpen, setDialogOpen] = useState(false)

  return (
    <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
      <DialogTrigger asChild>
        <Button disabled={disabled}>
          <Plus className="h-4 w-4 mr-2" />
          Add API Key
        </Button>
      </DialogTrigger>

      <DialogContent className="sm:max-w-md">
        <ApiKeyForm
          providers={providers}
          header={
            <DialogHeader>
              <DialogTitle>Add API Key</DialogTitle>
              <DialogDescription>
                Select a provider and paste your key. It will be encrypted before storage.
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
