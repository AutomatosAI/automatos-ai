'use client'

/**
 * PRD-293 US-404, US-106, D19, D31 — Auto's heartbeat, as before and saved with the section's Save: on or off,
 * and while on its interval, active hours, time zone and checklist. A saved change applies within about a minute.
 * Its reports go where Notifications sends "Heartbeat complete": the card says so, with a link, and has no
 * channel of its own. Run now and the last result are in the side column, for owners and admins (D28).
 */
import Link from 'next/link'

import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { settingsSectionHref } from '@/lib/settings/sections'
import { AutoCard } from './auto-card'
import { AutoRow, autoAnchor, useAutoForm, useShown } from './auto-form-context'
import { AreaControl, SelectControl, TextControl, TimeControl, ToggleControl } from './controls'
import {
  CHECKLIST_PLACEHOLDER, HEARTBEAT_OFF_LINE, HELP, INTERVALS, REPORTS_LABEL, REPORTS_LEAD, REPORTS_LINK, REPORTS_TAIL, TIMEZONE_PLACEHOLDER,
  TO, intervalLabel,
} from './copy'
import { ON, OFF } from '@/components/settings/parts/parts-copy'

const INTERVAL_OPTIONS = INTERVALS.map((option) => ({ value: String(option.value), label: option.label }))
const DECIMAL = 10
/** The rows drawn only while the heartbeat is on. */
const ROWS_WHILE_ON = [
  'heartbeat.interval_minutes', 'heartbeat.active_hours_start', 'heartbeat.active_hours_end', 'heartbeat.timezone',
  'heartbeat.checklist',
] as const

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/** A row of the heartbeat with a text, time or list field. */
function FieldRow({ path, help, kind }: { readonly path: string; readonly help: string; readonly kind: 'time' | 'text' | 'list' }) {
  const form = useAutoForm()
  const value = text(useShown(path))
  const onChange = (next: string) => form.edit(path, next)
  return (
    <AutoRow
      path={path} help={help} value={value || null}
      control={(ids) => {
        if (kind === 'time') return <TimeControl ids={ids} value={value} onChange={onChange} />
        if (kind === 'list') return <AreaControl ids={ids} value={value} placeholder={CHECKLIST_PLACEHOLDER} onChange={onChange} />
        return <TextControl ids={ids} value={value} placeholder={TIMEZONE_PLACEHOLDER} onChange={onChange} />
      }}
    />
  )
}

function ReportsLine() {
  return (
    <div className="flex flex-col gap-1 py-4" data-testid="heartbeat-reports">
      <span className="text-sm font-medium text-foreground">{REPORTS_LABEL}</span>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">
        {REPORTS_LEAD}{' '}
        <Link href={settingsSectionHref('notifications')} className="text-foreground underline underline-offset-[3px]">{REPORTS_LINK}</Link>{' '}
        {REPORTS_TAIL}
      </p>
    </div>
  )
}

/** While the heartbeat is off: where its other settings are. A search result for one of them lands here. */
function OffLine() {
  return (
    <p className="m-0 py-4 text-[12.5px] leading-normal text-muted-foreground" data-testid="heartbeat-off-line">
      {ROWS_WHILE_ON.map((path) => <span key={path} id={autoAnchor(path)} />)}
      {HEARTBEAT_OFF_LINE}
    </p>
  )
}

function heartbeatSummary(enabled: boolean, minutes: number, from: string, until: string): string {
  return enabled ? `${ON} · ${intervalLabel(minutes)}, ${from} ${TO} ${until}` : OFF
}

export function HeartbeatCard({ opening }: { readonly opening: CardOpening }) {
  const form = useAutoForm()
  const enabled = useShown('heartbeat.enabled') === true
  const minutes = Number(useShown('heartbeat.interval_minutes'))
  const from = text(useShown('heartbeat.active_hours_start'))
  const until = text(useShown('heartbeat.active_hours_end'))
  return (
    <AutoCard id="heartbeat" opening={opening} summary={heartbeatSummary(enabled, minutes, from, until)}>
      <AutoRow
        path="heartbeat.enabled" help={HELP.heartbeat} value={enabled ? ON : OFF}
        control={(ids) => <ToggleControl ids={ids} checked={enabled} onChange={(next) => form.edit('heartbeat.enabled', next)} />}
      />
      {!enabled && <OffLine />}
      {enabled && (
        <>
          <AutoRow
            path="heartbeat.interval_minutes" help={HELP.interval} value={intervalLabel(minutes)}
            control={(ids) => (
              <SelectControl ids={ids} options={INTERVAL_OPTIONS} value={String(minutes)}
                onChange={(next) => form.edit('heartbeat.interval_minutes', parseInt(next, DECIMAL))} />
            )}
          />
          <FieldRow path="heartbeat.active_hours_start" help={HELP.activeFrom} kind="time" />
          <FieldRow path="heartbeat.active_hours_end" help={HELP.activeUntil} kind="time" />
          <FieldRow path="heartbeat.timezone" help={HELP.timezone} kind="text" />
          <FieldRow path="heartbeat.checklist" help={HELP.checklist} kind="list" />
        </>
      )}
      <ReportsLine />
    </AutoCard>
  )
}
