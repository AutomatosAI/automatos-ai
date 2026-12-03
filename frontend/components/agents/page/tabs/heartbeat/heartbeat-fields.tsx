'use client'

/** PRD-291 §4.3 — the Heartbeat fields an editor changes. Each takes the draft and one change handler. */
import Link from 'next/link'

import { Checkbox } from '@/components/ui/checkbox'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { READABLE_CLASS } from '../../tab-layout'
import * as copy from './heartbeat-copy'
import { ENABLE_SWITCH_ID } from './heartbeat-layout'
import {
  REPORT_TO_AUTO, REPORT_TO_WEBHOOK, REPORT_TO_WORKSPACE, intervalOptionsFor, reportChoiceOf,
} from './heartbeat-model'
import type { HeartbeatConfig, HeartbeatField } from './heartbeat-model'

/** A field's hint: muted, and never wider than the readable measure (§4.9a). */
const HINT_CLASS = `text-xs text-muted-foreground ${READABLE_CLASS}`

export type HeartbeatChange = <K extends HeartbeatField>(key: K, value: HeartbeatConfig[K]) => void

interface FieldsProps {
  readonly draft: HeartbeatConfig
  readonly onChange: HeartbeatChange
}

export function EnableField({ draft, onChange }: FieldsProps) {
  return (
    <div className="flex items-center justify-between">
      <div>
        <Label className="flex items-center gap-1">{copy.ENABLE_LABEL} <InlineHelp id="agents.config.heartbeat.enable" size="sm" /></Label>
        <p className={HINT_CLASS}>{copy.ENABLE_HINT}</p>
      </div>
      <Switch id={ENABLE_SWITCH_ID} checked={draft.enabled} onCheckedChange={(v) => onChange('enabled', v)} aria-label={copy.ENABLE_LABEL} />
    </div>
  )
}

interface IntervalFieldProps extends FieldsProps {
  /** The saved interval: offered as its own choice when it is not one of the list's. */
  readonly stored: number
}

export function IntervalField({ draft, stored, onChange }: IntervalFieldProps) {
  return (
    <div className="space-y-2">
      <Label className="flex items-center gap-1">{copy.INTERVAL_LABEL} <InlineHelp id="agents.config.heartbeat.interval" size="sm" /></Label>
      <Select value={String(draft.interval_minutes)} onValueChange={(v) => onChange('interval_minutes', Number(v))}>
        <SelectTrigger aria-label={copy.INTERVAL_LABEL}><SelectValue /></SelectTrigger>
        <SelectContent>
          {intervalOptionsFor(stored).map((option) => (
            <SelectItem key={option.minutes} value={String(option.minutes)}>{option.label}</SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function HourInput({ label, value, onChange }: { label: string; value: string; onChange: (value: string) => void }) {
  return (
    <div className="space-y-1">
      <Label className="text-xs">{label}</Label>
      <Input type="time" aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} />
    </div>
  )
}

export function ActiveHoursField({ draft, onChange }: FieldsProps) {
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <Label className="flex items-center gap-1">{copy.ACTIVE_HOURS_LABEL} <InlineHelp id="agents.config.heartbeat.active_hours" size="sm" /></Label>
        <div className="flex items-center gap-2">
          <Checkbox
            id="heartbeat-inherit-hours"
            checked={draft.inherit_active_hours}
            onCheckedChange={(v) => onChange('inherit_active_hours', v === true)}
          />
          <Label htmlFor="heartbeat-inherit-hours" className="text-xs cursor-pointer">{copy.INHERIT_HOURS_LABEL}</Label>
        </div>
      </div>
      {!draft.inherit_active_hours && (
        <div className="grid grid-cols-2 gap-4">
          <HourInput label={copy.HOURS_FROM} value={draft.active_hours_start} onChange={(v) => onChange('active_hours_start', v)} />
          <HourInput label={copy.HOURS_UNTIL} value={draft.active_hours_end} onChange={(v) => onChange('active_hours_end', v)} />
        </div>
      )}
    </div>
  )
}

export function PromptField({ draft, onChange }: FieldsProps) {
  return (
    <div className="space-y-2">
      <Label className="flex items-center gap-1">{copy.PROMPT_LABEL} <InlineHelp id="agents.config.heartbeat.prompt" size="sm" /></Label>
      <Textarea
        aria-label={copy.PROMPT_LABEL}
        value={draft.prompt}
        onChange={(e) => onChange('prompt', e.target.value)}
        placeholder={copy.PROMPT_PLACEHOLDER}
        className="bg-secondary/50 min-h-[100px]"
      />
    </div>
  )
}

export function AutoActField({ draft, onChange }: FieldsProps) {
  return (
    <div className="flex items-center justify-between">
      <div>
        <Label className="flex items-center gap-1">{copy.AUTO_ACT_LABEL} <InlineHelp id="agents.config.heartbeat.auto_act" size="sm" /></Label>
        <p className={HINT_CLASS}>{copy.AUTO_ACT_HINT}</p>
      </div>
      <Switch checked={draft.auto_act} onCheckedChange={(v) => onChange('auto_act', v)} aria-label={copy.AUTO_ACT_LABEL} />
    </div>
  )
}

export function ReportToField({ draft, onChange }: FieldsProps) {
  const choice = reportChoiceOf(draft.report_to)
  return (
    <div className="space-y-2">
      <Label className="flex items-center gap-1">{copy.REPORT_TO_LABEL} <InlineHelp id="agents.config.heartbeat.report_to" size="sm" /></Label>
      <Select value={choice} onValueChange={(v) => onChange('report_to', v)}>
        <SelectTrigger aria-label={copy.REPORT_TO_LABEL}><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value={REPORT_TO_WORKSPACE}>{copy.REPORT_WORKSPACE_OPTION}</SelectItem>
          <SelectItem value={REPORT_TO_AUTO}>{copy.REPORT_AUTO_OPTION}</SelectItem>
          <SelectItem value={REPORT_TO_WEBHOOK}>{copy.REPORT_WEBHOOK_OPTION}</SelectItem>
        </SelectContent>
      </Select>
      <p className={HINT_CLASS} data-testid="heartbeat-report-help">
        {copy.REPORT_HELP[choice]}
        {choice === REPORT_TO_WORKSPACE && (
          <>
            {' '}
            <Link href={copy.NOTIFICATION_SETTINGS_HREF} className="underline">{copy.NOTIFICATION_SETTINGS_LINK}</Link>.
          </>
        )}
      </p>
    </div>
  )
}

export function WebhookField({ draft, onChange }: FieldsProps) {
  if (draft.report_to !== REPORT_TO_WEBHOOK) return null
  return (
    <div className="space-y-2">
      <Label htmlFor="heartbeat-webhook">{copy.WEBHOOK_LABEL}</Label>
      <Input
        id="heartbeat-webhook"
        type="url"
        value={draft.webhook_url}
        onChange={(e) => onChange('webhook_url', e.target.value)}
        placeholder={copy.WEBHOOK_PLACEHOLDER}
        className="bg-secondary/50"
      />
    </div>
  )
}
