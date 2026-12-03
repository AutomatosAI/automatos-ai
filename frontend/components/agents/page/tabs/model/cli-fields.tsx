'use client'

/**
 * PRD-290 §4.4 — a session agent's CLI and its model: the CLI from the host registry, saying which CLI no
 * online host runs (`GET /api/v1/cli-hosts/health`), and Model (optional), the CLI's own word for a model.
 * Moved from the Runtime section. Edits go to the page's settings form; Save sends them. A viewer reads
 * both as text.
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import {
  DEFAULT_CLI_PROVIDER, providerOptions, type CliAvailability, type RuntimeFields,
} from '@/components/agents/runtime-section'
import { CLI_LABEL, CLI_MODEL_HINT, CLI_MODEL_LABEL, CLI_MODEL_PLACEHOLDER } from './model-copy'
import { ReadOnlyValue } from './read-only-value'
import type { SetRuntimeField } from './model-tab-model'

export interface CliFieldsProps {
  readonly value: RuntimeFields
  readonly onChange: SetRuntimeField
  readonly canEdit: boolean
  /** The host registry's answer; null until it answers or when it cannot be read. */
  readonly availability: CliAvailability | null
}

export function CliFields({ value, onChange, canEdit, availability }: CliFieldsProps) {
  const provider = value.cli_provider || DEFAULT_CLI_PROVIDER
  const options = providerOptions(availability, provider)
  const entry = availability?.registry.find((e) => e.id === provider) ?? null
  if (!canEdit) {
    const chosen = options.find((option) => option.id === provider)
    return (
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2" data-testid="cli-fields">
        <ReadOnlyValue label={CLI_LABEL} value={chosen?.label ?? provider} testId="cli-provider-read-only" />
        <ReadOnlyValue label={CLI_MODEL_LABEL} value={value.cli_model.trim() || CLI_MODEL_PLACEHOLDER} testId="cli-model-read-only" />
      </div>
    )
  }
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2" data-testid="cli-fields">
      <div className="space-y-1">
        <Label htmlFor="cli-provider" className="text-xs">{CLI_LABEL}</Label>
        <Select value={provider} onValueChange={(next) => onChange('cli_provider', next)}>
          <SelectTrigger id="cli-provider"><SelectValue /></SelectTrigger>
          <SelectContent>
            {options.map((option) => (
              <SelectItem key={option.id} value={option.id}>
                {option.label}
                {option.note ? ` (${option.note})` : ''}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className="space-y-1">
        <Label htmlFor="cli-model" className="text-xs">{CLI_MODEL_LABEL}</Label>
        <Input
          id="cli-model"
          placeholder={entry?.model_placeholder ?? CLI_MODEL_PLACEHOLDER}
          value={value.cli_model}
          onChange={(e) => onChange('cli_model', e.target.value)}
        />
        <p className="text-xs text-muted-foreground">{entry?.model_hint ?? CLI_MODEL_HINT}</p>
      </div>
    </div>
  )
}
