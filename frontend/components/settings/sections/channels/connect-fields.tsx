'use client'

/**
 * PRD-293 US-112, US-407 — the rows of a platform's connect form, drawn from what its driver declares: the
 * connection mode (a choice only where the platform offers more than one) and each field, required first, then
 * the optional ones. A field is typed into an empty password input and never drawn back. A reader sees each
 * row's value as text and no input.
 */
import { cn } from '@/lib/utils'
import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { ChannelConfigField, ChannelMode, ChannelPlatform } from '@/components/settings/channels/channel-types'

import { hasModeChoice, modeHint, modeLabel, modeName } from './channel-platforms'
import { MODE_LABEL, OPTIONAL_HELP, REQUIRED } from './copy'

const INPUT_CLASS = cn(
  'h-9 w-[16rem] max-w-full rounded-lg border border-input bg-card px-2.5 font-mono text-[13.5px] text-foreground placeholder:text-muted-foreground aria-[invalid=true]:border-destructive',
  FOCUS_RING, TOUCH_TARGET,
)
const SEGMENT_CLASS = cn('h-[30px] rounded-md px-3 text-[13px] font-medium', FOCUS_RING, TOUCH_TARGET)

export interface ModeRowProps {
  readonly platform: ChannelPlatform
  readonly mode: ChannelMode
  readonly readOnly: boolean
  readonly onChange: (mode: ChannelMode) => void
}

export function ModeRow({ platform, mode, readOnly, onChange }: ModeRowProps) {
  const choice = hasModeChoice(platform) && !readOnly
  return (
    <SettingRow
      label={MODE_LABEL} help={modeHint(mode)} readOnly={!choice} value={modeName(mode)} testId="connect-mode"
      control={({ labelId }) => (
        <div role="radiogroup" aria-labelledby={labelId} className="flex gap-1 rounded-lg border border-border bg-secondary/50 p-[3px]">
          {platform.modes.map((option) => (
            <button
              key={option} type="button" role="radio" aria-checked={option === mode} onClick={() => onChange(option)}
              className={cn(SEGMENT_CLASS, option === mode ? 'bg-card text-foreground shadow-sm' : 'text-muted-foreground')}
            >
              {modeLabel(platform, option)}
            </button>
          ))}
        </div>
      )}
    />
  )
}

export interface FieldRowProps {
  readonly field: ChannelConfigField
  readonly optional: boolean
  readonly value: string
  readonly invalid: boolean
  readonly readOnly: boolean
  readonly onChange: (value: string) => void
}

export function FieldRow({ field, optional, value, invalid, readOnly, onChange }: FieldRowProps) {
  return (
    <SettingRow
      label={field.label} help={optional ? OPTIONAL_HELP : undefined} readOnly={readOnly} testId={`connect-field-${field.key}`}
      control={({ controlId, helpId }) => (
        <input
          id={controlId} type="password" autoComplete="new-password" spellCheck={false} aria-describedby={helpId}
          aria-invalid={invalid} placeholder={field.placeholder} value={value}
          onChange={(event) => onChange(event.target.value)} className={INPUT_CLASS}
        />
      )}
    >
      {invalid && <p className="m-0 text-[12.5px] text-destructive">{REQUIRED}</p>}
    </SettingRow>
  )
}
