'use client'

/**
 * PRD-293 US-410, D24, D27, D29 — one limit: its label, where its value comes from (with Reset when it was set
 * here), the input with its unit, and lines under it that say what applies while it is not set here (the spec's
 * `whenUnset`): "no limit" for the spend limit; the server's sentence for the per-address limit, which applies
 * only while the policy plane is on; nothing for a server key's ceiling, which always applies and shows its value.
 * A row the install's lock holds is the locked row, its input disabled, with the sentence saying why. Read-only,
 * the value is text. A row the person emptied says that an empty box is not saved, and that Reset removes a limit
 * set here.
 */
import type { ReactNode } from 'react'

import { SourceChip } from '@/components/settings/parts/source-chip'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { Input } from '@/components/ui/input'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  CLEARED_KEPT, CLEARED_USE_RESET, ENVIRONMENT_TAKEOVER_LINE, NOT_SET_LINE, NO_LIMIT, SPEND_PREFIX, dollars, policyPlaneLine,
} from './copy'
import type { LimitSpec } from './copy'
import { isLocked, rowName, sourceOf } from './install-rows'

export interface LimitRowProps {
  readonly spec: LimitSpec
  readonly row: SystemSetting
  /** The text the input shows; empty when no limit is set. */
  readonly text: string
  readonly readOnly: boolean
  readonly onChange: (text: string) => void
  /** The person emptied the row while it shows a value: an empty box is not saved. */
  readonly cleared?: boolean
  /** Pressed on Reset; absent when the row cannot be reset by this person. */
  readonly onReset?: () => void
  /** Under the row: the spend bar. */
  readonly children?: ReactNode
}

function readOnlyValue(spec: LimitSpec, text: string): string {
  if (text === '') return NO_LIMIT
  return spec.kind === 'money' ? `${dollars(Number(text))} ${spec.unit}` : `${text} ${spec.unit}`
}

/** What applies while the row is not set here, in words; null when nothing needs saying. */
function unsetLine(spec: LimitSpec, row: SystemSetting, text: string): string | null {
  if (spec.whenUnset === 'no-limit') return text === '' ? NOT_SET_LINE : null
  if (spec.whenUnset === 'applies' || row.source === 'here') return null
  return row.help || policyPlaneLine(row.source === 'environment' ? row.value : row.default_value, row.source === 'environment')
}

interface StatusLinesProps {
  readonly spec: LimitSpec
  readonly row: SystemSetting
  readonly text: string
  readonly cleared: boolean
}

function StatusLines({ spec, row, text, cleared }: StatusLinesProps) {
  return (
    <>
      {cleared && (
        <p role="status" className="m-0 text-[12.5px] text-foreground" data-testid="limit-cleared">
          {row.source === 'here' ? CLEARED_USE_RESET : CLEARED_KEPT}
        </p>
      )}
      <UnsetLines spec={spec} row={row} text={cleared ? null : text} />
    </>
  )
}

function UnsetLines({ spec, row, text }: { readonly spec: LimitSpec; readonly row: SystemSetting; readonly text: string | null }) {
  const lines = [
    text === null ? null : unsetLine(spec, row, text),
    row.source === 'environment' && !isLocked(row) ? ENVIRONMENT_TAKEOVER_LINE : null,
  ].filter((line): line is string => line !== null)
  return (
    <>
      {lines.map((line) => <p key={line} className="m-0 text-[12.5px] text-muted-foreground" data-testid="limit-status">{line}</p>)}
    </>
  )
}

export function LimitRow({ spec, row, text, readOnly, onChange, cleared = false, onReset, children }: LimitRowProps) {
  const control = (ids: RowIds) => (
    <span className="inline-flex items-center gap-2">
      {spec.kind === 'money' && <span className="text-[13px] text-muted-foreground">{SPEND_PREFIX}</span>}
      <Input
        id={ids.controlId} value={text} inputMode={spec.kind === 'money' ? 'decimal' : 'numeric'}
        placeholder={NO_LIMIT} aria-describedby={ids.helpId} disabled={ids.disabled}
        onChange={(event) => onChange(event.target.value)} className="h-9 w-28 rounded-lg font-mono text-[13.5px]"
      />
      <span className="whitespace-nowrap text-[12.5px] text-muted-foreground">{spec.unit}</span>
    </span>
  )
  return (
    <SettingRow
      label={spec.label} help={spec.help} keyName={rowName(spec)} testId={spec.testId} readOnly={readOnly}
      value={readOnlyValue(spec, text)} control={control} lockedReason={isLocked(row) ? LOCKED_BY_ENVIRONMENT : undefined}
      marks={<SourceChip source={sourceOf(row)} label={spec.label} onReset={onReset} />}
      id={settingAnchor(spec.category, spec.key)}
    >
      <StatusLines spec={spec} row={row} text={text} cleared={cleared && !readOnly} />
      {children}
    </SettingRow>
  )
}
