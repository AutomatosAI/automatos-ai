'use client'

/**
 * PRD-293 §4.7, D32 — a secret's row. It shows only whether the secret is set ("Set", "Not set"), and when and
 * by whom when the caller has it. The old value is never shown, not even in part: this part takes no value.
 *
 * - **Set:** Replace and Remove. Replace opens an empty field under the row with its own Save key and Cancel;
 *   the saved value stays in use until the new one is saved. Remove asks once, then calls back; the question
 *   carries the caller's warning line (`removeWarning`) where it gives one.
 * - **Not set:** the empty field and Save key.
 * - **Read-only or locked:** the state and when, with no field and no button.
 *
 * A secret is saved on its own: it takes no part in the section's Save, and the section's Reset never clears it.
 */
import { useState, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { REMOVE, REPLACE, SAVE_KEY, setWhenLine } from './parts-copy'
import { RefusedLine, SavedWord } from './save-status'
import { NewSecretForm, RemoveSecretConfirm, SecretState } from './secret-parts'
import { SettingRow } from './setting-row'
import { useInstantSave } from './use-instant-save'

export interface SecretFieldProps {
  readonly label: string
  readonly help?: ReactNode
  readonly keyName?: string
  readonly isSet: boolean
  /** When it was set (an ISO time), where the server recorded it. */
  readonly setAt?: string | null
  /** Who set it (a person's name), where the server recorded it. */
  readonly setBy?: string | null
  /** Saves a new value; rejects when the save was refused. */
  readonly onSave: (value: string) => Promise<void>
  /** Told the new value while it is typed and not saved, for a caller with a second button that saves it. */
  readonly onTyped?: (value: string) => void
  /** Removes the saved value; rejects when refused. Absent: no Remove. */
  readonly onRemove?: () => Promise<void>
  /** A line in the Remove question saying what else removing it takes away (who loses access). */
  readonly removeWarning?: string
  /** The save button's words; "Save key" by default. */
  readonly saveLabel?: string
  readonly readOnly?: boolean
  readonly lockedReason?: string
  readonly testId?: string
  /** What a link to this setting names (`settingAnchor`). */
  readonly id?: string
}

interface StatusProps {
  readonly isSet: boolean
  readonly when: string | null
  readonly actions: ReactNode
}

/** The right side: the state, the buttons, and when it was set. */
function SecretStatus({ isSet, when, actions }: StatusProps) {
  return (
    <div className="flex flex-col items-end gap-1.5">
      <div className="flex flex-wrap items-center justify-end gap-2.5">
        <SecretState isSet={isSet} />
        {actions}
      </div>
      {when && <span data-testid="secret-when" className="text-right text-xs text-muted-foreground">{when}</span>}
    </div>
  )
}

export function SecretField(props: SecretFieldProps) {
  const { label, isSet, onSave, onRemove, readOnly, lockedReason, saveLabel = SAVE_KEY } = props
  const saving = useInstantSave()
  const removing = useInstantSave()
  const [replacing, setReplacing] = useState(false)
  const [asking, setAsking] = useState(false)
  const editable = !readOnly && !lockedReason
  const showForm = editable && (!isSet || replacing)
  const busy = saving.phase === 'saving' || removing.phase === 'saving'

  const saveNew = async (value: string) => {
    const made = await saving.run(() => onSave(value))
    if (made) setReplacing(false)
    return made
  }
  const remove = async () => {
    setAsking(false)
    if (onRemove) await removing.run(onRemove)
  }

  const actions = editable && isSet && !replacing && (
    <>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={busy} onClick={() => { saving.reset(); setReplacing(true) }}>{REPLACE}</Button>
      {onRemove && (
        <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} disabled={busy} onClick={() => setAsking(true)}>
          {REMOVE}
        </Button>
      )}
    </>
  )

  return (
    <SettingRow
      label={label} help={props.help} keyName={props.keyName} lockedReason={lockedReason} testId={props.testId} id={props.id}
      control={(
        <>
          <SavedWord save={saving} />
          <SecretStatus isSet={isSet} when={isSet ? setWhenLine(props.setAt, props.setBy) : null} actions={actions} />
        </>
      )}
    >
      {showForm && (
        <NewSecretForm
          label={label} saveLabel={saveLabel} busy={busy} onSave={saveNew} onTyped={props.onTyped}
          onCancel={isSet ? () => { saving.reset(); setReplacing(false) } : undefined}
        />
      )}
      <RefusedLine save={saving} />
      <RefusedLine save={removing} />
      {onRemove && (
        <RemoveSecretConfirm
          label={label} open={asking} busy={busy} warning={props.removeWarning}
          onConfirm={() => { void remove() }} onCancel={() => setAsking(false)}
        />
      )}
    </SettingRow>
  )
}
