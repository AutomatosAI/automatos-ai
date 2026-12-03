'use client'

/**
 * The fields of the key form (`api-key-form.tsx`): the provider, the key with the provider's notes,
 * the fields only some providers' keys carry, and a display name. Each input's id comes from the
 * form, so two forms on one page never share one.
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import type { ProviderOption } from './api-keys-types'

interface ProviderSelectProps {
  id: string
  providers: ProviderOption[]
  value: string
  onChange: (value: string) => void
}

export function ProviderSelect({ id, providers, value, onChange }: ProviderSelectProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>Provider</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger id={id}>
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
  )
}

interface ApiKeyFieldProps {
  id: string
  /** The provider's key may be left empty (PRD-285: your own model server). */
  optional: boolean
  placeholder: string
  value: string
  onChange: (value: string) => void
  /** The provider's trial, rate-limit and setup notes, shown under the key. */
  notes: string[]
  /** The input's test id (the key card's own, PRD-287 D12). */
  testId?: string
}

/** The key input, labelled optional where the provider's key may be empty, with the provider's notes. */
export function ApiKeyField(props: ApiKeyFieldProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor={props.id}>{props.optional ? 'API Key (optional)' : 'API Key'}</Label>
      <Input
        id={props.id}
        type="password"
        placeholder={props.placeholder}
        value={props.value}
        onChange={(e) => props.onChange(e.target.value)}
        autoComplete="off"
        spellCheck={false}
        data-testid={props.testId}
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
  /** The ids of the endpoint and workspace inputs. */
  endpointId: string
  workspaceIdId: string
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
export function ProviderKeyFields(props: ProviderKeyFieldsProps) {
  return (
    <>
      {props.endpointHint && (
        <div className="space-y-2">
          <Label htmlFor={props.endpointId}>{props.endpointLabel}</Label>
          <Input
            id={props.endpointId}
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
          <Label htmlFor={props.workspaceIdId}>Workspace ID</Label>
          <Input
            id={props.workspaceIdId}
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

interface DisplayNameFieldProps {
  id: string
  value: string
  onChange: (value: string) => void
}

export function DisplayNameField({ id, value, onChange }: DisplayNameFieldProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>Display Name</Label>
      <Input
        id={id}
        placeholder="e.g. Production GPT-4 Key"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
      <p className="text-xs text-muted-foreground">
        Optional label to help identify this key.
      </p>
    </div>
  )
}
