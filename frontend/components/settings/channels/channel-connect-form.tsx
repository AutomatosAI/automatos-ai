'use client'

/** PRD-293 US-112: the connect form for one served platform, drawn from the fields its driver declares. */
import { useState } from 'react'
import { Loader2, Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { toast } from 'sonner'
import type { ChannelConfigField, ChannelMode, ChannelPlatform } from './channel-types'
import type { ChannelActions } from './use-channels'
import { connectChannel } from './channel-commands'
import {
  defaultModeFor,
  hasModeChoice,
  missingRequired,
  modeHint,
  modeLabel,
  needsPublicUrlLocally,
  platformHelpLink,
} from './channel-platforms'

const ERROR_FIELD_CLASS = 'border-[hsl(var(--destructive))] focus-visible:ring-[hsl(var(--destructive))]'

interface FieldProps {
  field: ChannelConfigField
  value: string
  invalid: boolean
  onChange: (value: string) => void
}

function ConfigField({ field, value, invalid, onChange }: FieldProps) {
  return (
    <div className="space-y-1">
      <Label className="text-xs">{field.label}</Label>
      <Input
        type="password"
        placeholder={field.placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        aria-label={field.label}
        aria-invalid={invalid}
        className={invalid ? ERROR_FIELD_CLASS : undefined}
      />
      {invalid && <p className="text-xs text-[hsl(var(--destructive))]">Required</p>}
    </div>
  )
}

function ModePicker({ platform, mode, onChange }: { platform: ChannelPlatform; mode: ChannelMode; onChange: (mode: ChannelMode) => void }) {
  return (
    <div className="space-y-1">
      <Label className="text-xs">Connection mode</Label>
      <select
        value={mode}
        onChange={(e) => onChange(e.target.value as ChannelMode)}
        aria-label="Connection mode"
        className="w-full h-9 rounded-md border border-input bg-background px-3 text-sm"
      >
        {platform.modes.map((option) => (
          <option key={option} value={option}>{modeLabel(platform, option)}</option>
        ))}
      </select>
      <p className="text-[10px] text-muted-foreground">{modeHint(mode)}</p>
    </div>
  )
}

function requiredMessage(missing: ChannelConfigField[]): string {
  return missing.length === 1
    ? `${missing[0].label} is required`
    : `Missing required fields: ${missing.map((f) => f.label).join(', ')}`
}

export function ChannelConnectForm({ platform, actions }: { platform: ChannelPlatform; actions: ChannelActions }) {
  const [config, setConfig] = useState<Record<string, string>>({})
  const [mode, setMode] = useState<ChannelMode>(() => defaultModeFor(platform))
  const [invalid, setInvalid] = useState<ReadonlySet<string>>(new Set())
  const [connecting, setConnecting] = useState(false)
  const helpLink = platformHelpLink(platform.platform)

  const update = (key: string, value: string) => {
    setConfig((prev) => ({ ...prev, [key]: value }))
    setInvalid((prev) => new Set(Array.from(prev).filter((k) => k !== key)))
  }

  const submit = async () => {
    const missing = missingRequired(platform, config)
    setInvalid(new Set(missing.map((f) => f.key)))
    if (missing.length) {
      toast.error(requiredMessage(missing))
      return
    }
    setConnecting(true)
    const taken = await connectChannel(actions, platform, config, mode)
    setConnecting(false)
    if (taken) setConfig({})
  }

  const renderField = (field: ChannelConfigField) => (
    <ConfigField key={field.key} field={field} value={config[field.key] ?? ''} invalid={invalid.has(field.key)} onChange={(v) => update(field.key, v)} />
  )

  return (
    <>
      <div className="space-y-3 flex-1">
        {hasModeChoice(platform) && <ModePicker platform={platform} mode={mode} onChange={setMode} />}
        {needsPublicUrlLocally(platform) && (
          <p className="text-[10px] text-muted-foreground" data-testid={`public-url-note-${platform.platform}`}>
            Inbound messages for {platform.display_name} need a public URL for this orchestrator — put a tunnel in front of it on a local install. Outbound delivery works without one.
          </p>
        )}
        {platform.required_config.map(renderField)}
        {platform.optional_config.length > 0 && (
          <div className="space-y-3 pt-1">
            <p className="text-[10px] uppercase text-muted-foreground">Optional</p>
            {platform.optional_config.map(renderField)}
          </div>
        )}
      </div>
      <div className="flex gap-2 mt-4 pt-3 border-t border-border/30">
        <Button size="sm" variant="outline" onClick={submit} disabled={connecting}>
          {connecting ? <Loader2 className="h-3 w-3 animate-spin mr-1" /> : <Plus className="h-3 w-3 mr-1" />}
          Connect
        </Button>
        {helpLink && (
          <Button size="sm" variant="ghost" className="text-muted-foreground" asChild>
            <a href={helpLink} target="_blank" rel="noreferrer">Setup Guide</a>
          </Button>
        )}
      </div>
    </>
  )
}
