'use client'

/**
 * PRD-291 §4.4 — a session agent's CLI and its model: the CLI from the host registry, saying which CLI no
 * online host runs (`GET /api/v1/cli-hosts/health`), and Model (optional), the CLI's own word for a model.
 * Moved from the Runtime section. Edits go to the page's settings form; Save sends them. A viewer reads
 * both as text.
 *
 * §4.9a: the two sit side by side when the width they are given holds both, and stack when it does not
 * (`TabPair of="field"`), whatever the window's width.
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import {
  DEFAULT_CLI_PROVIDER, providerOptions, type CliAvailability, type RuntimeFields,
} from '@/components/agents/runtime-section'
import { CLI_LABEL, CLI_MODEL_HINT, CLI_MODEL_LABEL, CLI_MODEL_PLACEHOLDER } from './model-copy'
import { READABLE_CLASS, TabPair } from '@/components/shared/page/columns'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'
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
      <TabPair of="field" testId="cli-fields">
        <ReadOnlyValue label={CLI_LABEL} value={chosen?.label ?? provider} testId="cli-provider-read-only" />
        <ReadOnlyValue label={CLI_MODEL_LABEL} value={value.cli_model.trim() || CLI_MODEL_PLACEHOLDER} testId="cli-model-read-only" />
      </TabPair>
    )
  }
  return (
    <TabPair of="field" testId="cli-fields">
      <div className="min-w-0 space-y-1">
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
      <div className="min-w-0 space-y-1">
        <Label htmlFor="cli-model" className="text-xs">{CLI_MODEL_LABEL}</Label>
        <Input
          id="cli-model"
          placeholder={entry?.model_placeholder ?? CLI_MODEL_PLACEHOLDER}
          value={value.cli_model}
          onChange={(e) => onChange('cli_model', e.target.value)}
        />
        <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{entry?.model_hint ?? CLI_MODEL_HINT}</p>
      </div>
    </TabPair>
  )
}
