'use client'

/**
 * PRD-293 §4.6, §4.7, §4.10, D24, D30 — one row of the Advanced card, on the Settings parts: its label and help
 * from the register, its value in a control fit for its type (a list of choices, a number, a JSON value, text),
 * where the value comes from (`SourceChip`, with Reset on a row set here), and the lock with its reason when only
 * the environment can change it. A secret is a `SecretField`: never prefilled, saved and removed on its own.
 * A person who may only read sees the value as text and who can change it. The row carries the anchor a search
 * result's address names.
 */
import type { ReactNode } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { LOCKED_BY_ENVIRONMENT, setWhenLine } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SecretField } from '@/components/settings/parts/secret-field'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { SourceChip } from '@/components/settings/parts/source-chip'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import type { SystemSetting } from '@/lib/api/system-settings'
import { cn } from '@/lib/utils'

import { settingAnchor } from '../settings-register'
import { ADVANCED_WHO_CHANGES, BOOLEAN_WORDS } from './advanced-copy'
import { BOOLEAN_TYPE, choicesOf, controlOf, isLocked, rowLabel, sourceOf } from './advanced-rows'
import type { RowActions } from './use-advanced'

const FIELD_CLASS = cn(
  'h-9 w-[220px] max-w-full rounded-lg border border-input bg-card px-2.5 text-[13.5px] text-foreground',
  FOCUS_RING, TOUCH_TARGET,
)
const JSON_CLASS = cn(
  'min-h-[72px] w-[320px] max-w-full rounded-lg border border-input bg-card px-2.5 py-2 font-mono text-[12.5px] text-foreground',
  FOCUS_RING,
)

/** How a value reads: On or Off for a yes-or-no row, else as stored. */
function wordsFor(row: SystemSetting, value: string): string {
  return row.value_type === BOOLEAN_TYPE ? BOOLEAN_WORDS[value] ?? value : value
}

/** Why the row cannot be changed here: the environment's lock, or that the person may only read it. */
function reasonOf(row: SystemSetting, readOnly: boolean): string | undefined {
  if (isLocked(row)) return LOCKED_BY_ENVIRONMENT
  return readOnly ? ADVANCED_WHO_CHANGES : undefined
}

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
  const common = { id: ids.controlId, 'aria-describedby': ids.helpId, disabled: ids.disabled }
  const kind = controlOf(row)
  if (kind === 'choice') {
    return (
      <select {...common} className={FIELD_CLASS} value={value} onChange={(event) => onChange(event.target.value)}>
        {(choicesOf(row) ?? []).map((choice) => <option key={choice} value={choice}>{wordsFor(row, choice)}</option>)}
      </select>
    )
  }
  if (kind === 'json') {
    return <textarea {...common} className={JSON_CLASS} spellCheck={false} value={value} onChange={(event) => onChange(event.target.value)} />
  }
  return (
    <input {...common} className={FIELD_CLASS} autoComplete="off" spellCheck={false}
      type={kind === 'number' ? 'number' : 'text'} value={value} onChange={(event) => onChange(event.target.value)} />
  )
}

export interface AdvancedRowProps {
  readonly row: SystemSetting
  readonly value: string
  readonly onChange: (next: string) => void
  /** Draws the value as text, with who can change it. */
  readonly readOnly: boolean
  readonly actions: RowActions
}

function ValueRow({ row, value, onChange, readOnly, actions }: AdvancedRowProps) {
  const reset = useInstantSave()
  const label = rowLabel(row)
  const onReset = readOnly || isLocked(row) ? undefined : () => { void reset.run(() => actions.reset(row)) }
  return (
    <SettingRow
      label={label} help={rowHelp(row)} readOnly={readOnly} value={wordsFor(row, value)} lockedReason={reasonOf(row, readOnly)}
      marks={<SourceChip source={sourceOf(row)} label={label} onReset={onReset} />}
      control={(ids) => <ValueField row={row} value={value} onChange={onChange} ids={ids} />}
    >
      <RefusedLine save={reset} />
    </SettingRow>
  )
}

function SecretRow({ row, readOnly, actions }: Pick<AdvancedRowProps, 'row' | 'readOnly' | 'actions'>) {
  return (
    <SecretField
      label={rowLabel(row)} help={row.help ?? undefined} isSet={row.is_set === true} setAt={row.set_at} setBy={row.set_by_name}
      readOnly={readOnly} lockedReason={reasonOf(row, readOnly)}
      onSave={(value) => actions.saveSecret(row, value)} onRemove={() => actions.removeSecret(row)}
    />
  )
}

export function AdvancedRow(props: AdvancedRowProps) {
  const { row } = props
  return (
    <div id={settingAnchor(row.category, row.key)} data-testid="advanced-row" data-setting={`${row.category}.${row.key}`}>
      {row.is_sensitive ? <SecretRow row={row} readOnly={props.readOnly} actions={props.actions} /> : <ValueRow {...props} />}
    </div>
  )
}
