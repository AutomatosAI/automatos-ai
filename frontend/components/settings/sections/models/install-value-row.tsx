'use client'

/**
 * PRD-293 US-405, §4.6 — one row of the install's model settings: its label and help from the register, when and
 * by whom it was set, where its value comes from (Default, Set here with Reset, Set by the environment), and its
 * control (a list when the register gives choices, a number, or text). Its edit waits for the section's Save.
 *
 * A row the environment holds is a locked row with that reason; it offers no Reset. So is a row the install's model
 * lock holds (`lock`), drawn with the value the lock holds. The row carries its setting's anchor, so a settings
 * search result, or a link that names the setting, lands on it.
 */
import type { ReactNode } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { LOCKED_BY_ENVIRONMENT, setWhenLine } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import type { SystemSetting } from '@/lib/api/system-settings'
import { cn } from '@/lib/utils'
import type { RowLock } from './policy-locks'
import { choiceLabel, choicesOf, isNumberRow, lockedByEnvironment, rowLabel, storedValue, valueSourceOf } from './install-rows'

const FIELD_CLASS = cn(
  'h-9 w-[220px] max-w-full rounded-lg border border-input bg-card px-2.5 text-[13.5px] text-foreground',
  FOCUS_RING, TOUCH_TARGET,
)

/** The register's help, then when and by whom the row was set. */
function rowHelp(row: SystemSetting): ReactNode {
  const when = setWhenLine(row.set_at, row.set_by_name)
  if (!when) return row.help ?? undefined
  return <>{row.help}<span className="block">{when}</span></>
}

interface FieldProps {
  readonly row: SystemSetting
  readonly value: string
  readonly onChange: (next: string) => void
  readonly ids: RowIds
}

function ValueField({ row, value, onChange, ids }: FieldProps) {
  const choices = choicesOf(row)
  if (choices) {
    return (
      <select id={ids.controlId} aria-describedby={ids.helpId} className={FIELD_CLASS} value={value}
        onChange={(event) => onChange(event.target.value)}>
        {choices.map((choice) => <option key={choice} value={choice}>{choiceLabel(choice)}</option>)}
      </select>
    )
  }
  return (
    <input id={ids.controlId} aria-describedby={ids.helpId} className={FIELD_CLASS} autoComplete="off" spellCheck={false}
      type={isNumberRow(row) ? 'number' : 'text'} value={value} onChange={(event) => onChange(event.target.value)} />
  )
}

export interface InstallValueRowProps {
  readonly row: SystemSetting
  readonly value: string
  readonly onChange: (next: string) => void
  /** Puts the row back to the environment's value or the default; rejects when refused. */
  readonly onReset: () => Promise<void>
  /** The install's model lock on this row, when it holds it. */
  readonly lock?: RowLock
}

export function InstallValueRow({ row, value, onChange, onReset, lock }: InstallValueRowProps) {
  const reset = useInstantSave()
  const locked = lock !== undefined || lockedByEnvironment(row)
  const reason = lock?.reason ?? (locked ? LOCKED_BY_ENVIRONMENT : undefined)
  const label = rowLabel(row)
  return (
    <SettingRow
      id={settingAnchor(row.category, row.key)} label={label} help={rowHelp(row)} keyName={row.key} readOnly={locked} value={choiceLabel(lock?.value ?? storedValue(row))}
      lockedReason={reason} testId={`install-row-${row.category}-${row.key}`}
      marks={<SourceChip source={valueSourceOf(row)} label={label} onReset={locked ? undefined : () => { void reset.run(onReset) }} />}
      control={(ids) => <ValueField row={row} value={value} onChange={onChange} ids={ids} />}
    >
      <RefusedLine save={reset} />
    </SettingRow>
  )
}
