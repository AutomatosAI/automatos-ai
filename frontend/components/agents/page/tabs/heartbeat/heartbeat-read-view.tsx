'use client'

/** PRD-291 US-108 — the Heartbeat settings as text, for a viewer. */
import { ReadOnlyValue } from '@/components/shared/page/page-parts'
import * as copy from './heartbeat-copy'
import { INTERVAL_OPTIONS, REPORT_TO_AUTO, REPORT_TO_WEBHOOK, reportChoiceOf } from './heartbeat-model'
import type { HeartbeatConfig } from './heartbeat-model'

function reportToText(config: HeartbeatConfig): string {
  const choice = reportChoiceOf(config.report_to)
  if (choice === REPORT_TO_AUTO) return copy.REPORT_AUTO_OPTION
  return choice === REPORT_TO_WEBHOOK ? copy.REPORT_WEBHOOK_OPTION : copy.REPORT_WORKSPACE_OPTION
}

function intervalText(minutes: number): string {
  return INTERVAL_OPTIONS.find((option) => option.minutes === minutes)?.label ?? `Every ${minutes} minutes`
}

function hoursText(config: HeartbeatConfig): string {
  if (config.inherit_active_hours) return copy.INHERIT_HOURS_LABEL
  return `${config.active_hours_start} to ${config.active_hours_end}`
}

export function HeartbeatReadView({ config }: { config: HeartbeatConfig }) {
  return (
    <div className="space-y-4" data-testid="heartbeat-read-view">
      <ReadOnlyValue label={copy.ENABLE_LABEL} value={config.enabled ? copy.ON : copy.OFF} />
      {config.enabled && (
        <>
          <ReadOnlyValue label={copy.INTERVAL_LABEL} value={intervalText(config.interval_minutes)} />
          <ReadOnlyValue label={copy.ACTIVE_HOURS_LABEL} value={hoursText(config)} />
          <ReadOnlyValue label={copy.PROMPT_LABEL} value={config.prompt} />
          <ReadOnlyValue label={copy.AUTO_ACT_LABEL} value={config.auto_act ? copy.ON : copy.OFF} />
          <ReadOnlyValue label={copy.REPORT_TO_LABEL} value={reportToText(config)} />
          {reportChoiceOf(config.report_to) === REPORT_TO_WEBHOOK && <ReadOnlyValue label={copy.WEBHOOK_LABEL} value={config.webhook_url} />}
        </>
      )}
    </div>
  )
}
