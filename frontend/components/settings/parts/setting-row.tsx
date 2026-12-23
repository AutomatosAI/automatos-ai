'use client'

/**
 * PRD-293 §4.5, §4.10, D24 — one row of a card: the label and one line of help on the left, the control on the
 * right. A key name may sit small and in mono under the help; it is never the label.
 *
 * - **Read-only:** the value as plain text in the control's place; no control.
 * - **Locked:** a quiet secondary fill, a lock before the label, the reason in words under the help, and the
 *   control disabled (it sits in a disabled fieldset, and a control drawn by a function is told so).
 *
 * The control can be given as a function of the row's ids, so an input takes the label's `for` (`controlId`) and
 * a group (a switch's or a segmented control's) can name itself by the label (`labelId`).
 */
import { useId, type ReactNode } from 'react'
import { Lock } from 'lucide-react'

import { cn } from '@/lib/utils'
import { NOT_SET } from './parts-copy'

export interface RowIds {
  /** The id the label's `for` points at: give it to the input. */
  readonly controlId: string
  /** The label's id, for `aria-labelledby`. */
  readonly labelId: string
  /** The help line's id, for `aria-describedby`; undefined when the row has no help. */
  readonly helpId: string | undefined
  /** True on a locked row. */
  readonly disabled: boolean
}

export interface SettingRowProps {
  readonly label: string
  /** One line of help. */
  readonly help?: ReactNode
  /** The setting's key, small and in mono under the help. */
  readonly keyName?: string
  /** Marks after the label: a `ChangedMark` or a `SourceChip`. */
  readonly marks?: ReactNode
  readonly control?: ReactNode | ((ids: RowIds) => ReactNode)
  /** Draws `value` as plain text and no control. */
  readonly readOnly?: boolean
  /** The value as words, for a read-only row; NOT_SET when empty. */
  readonly value?: ReactNode
  /** Why the row is locked; one of the copy file's sentences, or the section's. Locks the row when given. */
  readonly lockedReason?: string
  /** Under the row: a secret's field, a bar, a refusal. */
  readonly children?: ReactNode
  readonly testId?: string
  /** The row's anchor (`settingAnchor`): an address whose hash is this id opens the row's card and scrolls here. */
  readonly id?: string
}

function ReadOnlyText({ value }: { readonly value: ReactNode }) {
  const empty = value === null || value === undefined || value === ''
  return (
    <span data-testid="setting-row-value"
      className="text-right font-mono text-[13.5px] font-medium leading-snug text-foreground">
      {empty ? NOT_SET : value}
    </span>
  )
}

function LockedReason({ reason }: { readonly reason: string }) {
  return (
    <span data-testid="setting-row-locked" className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-foreground">
      <Lock className="h-[13px] w-[13px] shrink-0" aria-hidden="true" />
      {reason}
    </span>
  )
}

interface RowTextProps extends Pick<SettingRowProps, 'label' | 'help' | 'keyName' | 'marks' | 'lockedReason'> {
  readonly ids: RowIds
  readonly labelled: boolean
}

/** The left side: label and marks, help, key name, and a locked row's reason. */
function RowText({ label, help, keyName, marks, lockedReason, ids, labelled }: RowTextProps) {
  const labelClass = 'text-sm font-medium text-foreground'
  return (
    <div className="flex min-w-[12rem] flex-1 flex-col gap-1">
      <div className="flex flex-wrap items-center gap-2">
        {lockedReason && <Lock className="h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />}
        {labelled
          ? <label id={ids.labelId} htmlFor={ids.controlId} className={labelClass}>{label}</label>
          : <span id={ids.labelId} className={labelClass}>{label}</span>}
        {marks}
      </div>
      {help && <span id={ids.helpId} className="max-w-[56ch] text-[12.5px] leading-normal text-muted-foreground">{help}</span>}
      {keyName && <span className="font-mono text-[11px] leading-snug text-muted-foreground">{keyName}</span>}
      {lockedReason && <LockedReason reason={lockedReason} />}
    </div>
  )
}

export function SettingRow(props: SettingRowProps) {
  const { control, readOnly, value, lockedReason, children, testId } = props
  const baseId = useId()
  const locked = Boolean(lockedReason)
  const ids: RowIds = {
    controlId: `${baseId}-control`,
    labelId: `${baseId}-label`,
    helpId: props.help ? `${baseId}-help` : undefined,
    disabled: locked,
  }
  const drawn = readOnly ? null : typeof control === 'function' ? control(ids) : control
  return (
    <div
      id={props.id}
      data-testid={testId}
      data-locked={locked || undefined}
      className={cn('flex flex-col gap-3 py-4', locked && '-mx-3 rounded-lg bg-secondary/55 px-3')}
    >
      <div className="flex flex-wrap items-start gap-x-6 gap-y-3">
        <RowText
          label={props.label} help={props.help} keyName={props.keyName} marks={props.marks}
          lockedReason={lockedReason} ids={ids} labelled={!readOnly && typeof control === 'function'}
        />
        <div className="flex min-h-[36px] shrink-0 items-center gap-2.5">
          {readOnly ? (
            <ReadOnlyText value={value} />
          ) : (
            <fieldset
              disabled={locked}
              aria-labelledby={typeof control === 'function' ? undefined : ids.labelId}
              className="m-0 flex min-w-0 items-center gap-2.5 border-0 p-0"
            >
              {drawn}
            </fieldset>
          )}
        </div>
      </div>
      {children}
    </div>
  )
}
