'use client'

/**
 * Add API Key dialog (PRD-54, issue #830).
 *
 * `POST /api/keys` validates the key before trusting it: a bad key still
 * comes back 201, stored `is_active=False`, with the outcome in the
 * response's `validation` field. On a failed validation this dialog shows
 * the provider's own error and stays open, instead of claiming success for
 * a key that was never going to work.
 */
import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { Loader2, Plus } from 'lucide-react'
import { apiClient } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  endpointLabel,
  endpointNote,
  endpointPlaceholder,
  keyIsOptional,
  keyPlaceholder,
  providerNotes,
  useProviderRegistry,
  workspaceIdPlaceholder,
} from '@/hooks/use-provider-registry'
import type { AddKeyPayload, ApiKeyOut, ProviderOption } from './api-keys-types'
import { WHERE_CALLS_GO_KEY } from './use-where-calls-go'

interface AddApiKeyDialogProps {
  providers: ProviderOption[]
  disabled?: boolean
}

export function AddApiKeyDialog({ providers, disabled = false }: AddApiKeyDialogProps) {
  const queryClient = useQueryClient()
  const registry = useProviderRegistry()

  const [dialogOpen, setDialogOpen] = useState(false)
  const [provider, setProvider] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpoint, setEndpoint] = useState('')
  const [workspaceId, setWorkspaceId] = useState('')
  const selectedNotes = providerNotes(registry, provider)
  const endpointHint = endpointPlaceholder(registry, provider)
  const workspaceHint = workspaceIdPlaceholder(registry, provider)
  // PRD-285: your own model server may need no key; its address field is "Address".
  const keyOptional = keyIsOptional(registry, provider)

  function resetForm() {
    setProvider('')
    setApiKey('')
    setDisplayName('')
    setEndpoint('')
    setWorkspaceId('')
  }

  const addKeyMutation = useMutation({
    mutationFn: (payload: AddKeyPayload) => apiClient.post<ApiKeyOut>('/api/keys', payload),
    onSuccess: (saved) => {
      queryClient.invalidateQueries({ queryKey: ['api-keys'] })
      queryClient.invalidateQueries({ queryKey: ['byok-preferences'] })
      queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      if (saved.validation && !saved.validation.valid) {
        // Stored inactive — never claim success for a key that failed. Keep
        // the dialog open so the user can see the error and fix the key.
        toast.error(`Key saved but failed validation: ${saved.validation.message}`)
        return
      }
      toast.success('API key added successfully')
      resetForm()
      setDialogOpen(false)
    },
    onError: (err: Error) => {
      toast.error(`Failed to add key: ${err.message}`)
    },
  })

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!provider || (!apiKey && !keyOptional)) {
      toast.error('Provider and API key are required')
      return
    }
    const base_url = endpointHint && endpoint.trim() ? endpoint.trim() : undefined
    const workspace_id = workspaceHint && workspaceId.trim() ? workspaceId.trim() : undefined
    addKeyMutation.mutate({ provider, api_key: apiKey, display_name: displayName, base_url, workspace_id })
  }

  return (
    <Dialog
      open={dialogOpen}
      onOpenChange={(open) => {
        setDialogOpen(open)
        if (!open) resetForm()
      }}
    >
      <DialogTrigger asChild>
        <Button disabled={disabled}>
          <Plus className="h-4 w-4 mr-2" />
          Add API Key
        </Button>
      </DialogTrigger>

      <DialogContent className="sm:max-w-md">
        <form onSubmit={handleSubmit}>
          <DialogHeader>
            <DialogTitle>Add API Key</DialogTitle>
            <DialogDescription>
              Select a provider and paste your key. It will be encrypted before storage.
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-4 py-4">
            <div className="space-y-2">
              <Label htmlFor="provider">Provider</Label>
              <Select value={provider} onValueChange={setProvider}>
                <SelectTrigger id="provider">
                  <SelectValue placeholder="Select provider" />
                </SelectTrigger>
                <SelectContent>
                  {providers.map((p) => (
                    <SelectItem key={p.value} value={p.value}>
                      {p.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <ApiKeyField
              optional={keyOptional}
              placeholder={provider ? keyPlaceholder(registry, provider) : 'sk-...'}
              value={apiKey}
              onChange={setApiKey}
              notes={selectedNotes}
            />

            <ProviderKeyFields
              endpointHint={endpointHint}
              endpointLabel={endpointLabel(registry, provider)}
              endpointNote={endpointNote(registry, provider)}
              endpoint={endpoint}
              onEndpointChange={setEndpoint}
              workspaceHint={workspaceHint}
              workspaceId={workspaceId}
              onWorkspaceIdChange={setWorkspaceId}
            />

            <div className="space-y-2">
              <Label htmlFor="display-name">Display Name</Label>
              <Input
                id="display-name"
                placeholder="e.g. Production GPT-4 Key"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Optional label to help identify this key.
              </p>
            </div>
          </div>

          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => setDialogOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={addKeyMutation.isPending}>
              {addKeyMutation.isPending && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
              Add Key
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

interface ApiKeyFieldProps {
  /** The provider's key may be left empty (PRD-285: your own model server). */
  optional: boolean
  placeholder: string
  value: string
  onChange: (value: string) => void
  /** The provider's trial, rate-limit and setup notes, shown under the key. */
  notes: string[]
}

/** The key input, labelled optional where the provider's key may be empty, with the provider's notes. */
function ApiKeyField(props: ApiKeyFieldProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor="api-key">{props.optional ? 'API Key (optional)' : 'API Key'}</Label>
      <Input
        id="api-key"
        type="password"
        placeholder={props.placeholder}
        value={props.value}
        onChange={(e) => props.onChange(e.target.value)}
        autoComplete="off"
      />
      {props.notes.length > 0 && (
        <div className="space-y-1" data-testid="provider-notes">
          {props.notes.map((note) => (
            <p key={note} className="text-xs text-muted-foreground">
              {note}
            </p>
          ))}
        </div>
      )}
    </div>
  )
}

interface ProviderKeyFieldsProps {
  endpointHint: string | null
  /** "Endpoint", or "Address" for your own model server (PRD-285). */
  endpointLabel: string
  /** Where the edition guards it, what the address must be (a public https:// one, PRD-285 §5.12); else null. */
  endpointNote: string | null
  endpoint: string
  onEndpointChange: (value: string) => void
  workspaceHint: string | null
  workspaceId: string
  onWorkspaceIdChange: (value: string) => void
}

/** The fields only some providers' keys carry: Azure's endpoint (#873), an Anthropic workspace (9 Oct 2026). */
function ProviderKeyFields(props: ProviderKeyFieldsProps) {
  return (
    <>
      {props.endpointHint && (
        <div className="space-y-2">
          <Label htmlFor="endpoint">{props.endpointLabel}</Label>
          <Input
            id="endpoint"
            type="url"
            placeholder={props.endpointHint}
            value={props.endpoint}
            onChange={(e) => props.onEndpointChange(e.target.value)}
            autoComplete="off"
          />
          {props.endpointNote && (
            <p className="text-xs text-muted-foreground" data-testid="endpoint-note">
              {props.endpointNote}
            </p>
          )}
        </div>
      )}
      {props.workspaceHint && (
        <div className="space-y-2">
          <Label htmlFor="workspace-id">Workspace ID</Label>
          <Input
            id="workspace-id"
            placeholder={props.workspaceHint}
            value={props.workspaceId}
            onChange={(e) => props.onWorkspaceIdChange(e.target.value)}
            autoComplete="off"
          />
        </div>
      )}
    </>
  )
}
