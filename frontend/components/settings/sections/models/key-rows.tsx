'use client'

/**
 * PRD-293 US-405 — the rows of a provider's card beside its key: the key's check (its state, and Test), the
 * fields some keys carry (Azure's endpoint, your own server's address, the workspace an organization key bills),
 * your own server's models, and the Remove that stays open on a key saved before a lock.
 *
 * The fields a key carries are sent with the key when it is saved, never with the section's Save. A reader sees
 * the saved address as text and who can change it.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON, FOCUS_RING, OUTLINE_BUTTON, StateChip } from '@/components/settings/parts/chips'
import { REMOVE } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { RemoveSecretConfirm } from '@/components/settings/parts/secret-parts'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { OwnServerModelsDialog } from '@/components/settings/own-server/own-server-models-dialog'
import { cn } from '@/lib/utils'
import {
  KEY_CHECK_HELP, KEY_CHECK_LABEL, KEY_INACTIVE, KEY_WORKS_NOW, LOCKED_KEY_HELP, LOCKED_KEY_LABEL, MANAGERS_ONLY,
  SAVE_ADDRESS, SAVED_WITH_THE_KEY, SERVER_MODELS_HELP, SERVER_MODELS_LABEL, SERVER_MODELS_READ, TESTING_KEY, TEST_KEY,
} from './copy'

const INPUT_CLASS = cn(
  'h-9 min-w-[14rem] rounded-lg border border-input bg-card px-2.5 font-mono text-[13.5px] text-foreground placeholder:text-muted-foreground',
  FOCUS_RING,
)

export interface KeyCheckRowProps {
  readonly state: string
  readonly inactive: boolean
  /** Null: Test is not offered (a reader, or a locked key), with this reason. */
  readonly lockedReason: string | null
  readonly readOnly: boolean
  readonly onTest: () => Promise<string>
}

export function KeyCheckRow({ state, inactive, lockedReason, readOnly, onTest }: KeyCheckRowProps) {
  const test = useInstantSave()
  const [result, setResult] = useState<string | null>(null)
  const run = () => {
    setResult(null)
    void test.run(async () => { setResult((await onTest()) || KEY_WORKS_NOW) })
  }
  return (
    <SettingRow
      label={KEY_CHECK_LABEL} help={KEY_CHECK_HELP} readOnly={readOnly} value={state} testId="key-check"
      lockedReason={lockedReason ?? undefined}
      marks={inactive ? <StateChip tone="warning" testId="key-inactive">{KEY_INACTIVE}</StateChip> : undefined}
      control={(
        <>
          <span className="text-[12.5px] text-foreground">{state}</span>
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={test.phase === 'saving'} onClick={run}>
            {test.phase === 'saving' ? TESTING_KEY : TEST_KEY}
          </Button>
        </>
      )}
    >
      {result && test.phase !== 'failed' && <p role="status" className="m-0 text-xs text-foreground">{result}</p>}
      <RefusedLine save={test} />
    </SettingRow>
  )
}

export interface KeyFieldRowProps {
  readonly label: string
  readonly help: string | null
  readonly placeholder: string | null
  readonly inputType?: 'text' | 'url'
  readonly optional?: boolean
  readonly value: string
  readonly onChange: (next: string) => void
  /** Why the field cannot be changed here (a reader, or a lock); null when it can. Then it is drawn as text. */
  readonly lockedReason: string | null
  /** Saves the field from its own button, for a provider whose key may be empty. */
  readonly onSave?: () => Promise<void>
  readonly testId?: string
}

/** A field a key carries; sent with the key when it is saved. */
export function KeyFieldRow(props: KeyFieldRowProps) {
  const saving = useInstantSave()
  const { lockedReason, onSave } = props
  const help = [props.help, SAVED_WITH_THE_KEY].filter(Boolean).join(' ')
  return (
    <SettingRow
      label={props.optional ? `${props.label} (optional)` : props.label} help={help} readOnly={lockedReason !== null}
      value={props.value} testId={props.testId}
      lockedReason={lockedReason ?? undefined}
      control={(ids) => (
        <>
          <input id={ids.controlId} aria-describedby={ids.helpId} type={props.inputType ?? 'url'} autoComplete="off" spellCheck={false}
            className={INPUT_CLASS} placeholder={props.placeholder ?? undefined} value={props.value}
            onChange={(event) => props.onChange(event.target.value)} />
          {onSave && (
            <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={saving.phase === 'saving' || !props.value.trim()}
              onClick={() => { void saving.run(onSave) }}>
              {SAVE_ADDRESS}
            </Button>
          )}
        </>
      )}
    >
      <RefusedLine save={saving} />
    </SettingRow>
  )
}

/** Your own server's models: the dialog that names them, for an owner or admin. */
export function ServerModelsRow({ readOnly }: { readonly readOnly: boolean }) {
  return (
    <SettingRow
      label={SERVER_MODELS_LABEL} help={SERVER_MODELS_HELP} readOnly={readOnly} value={SERVER_MODELS_READ}
      lockedReason={readOnly ? MANAGERS_ONLY : undefined} control={<OwnServerModelsDialog />} testId="server-models"
    />
  )
}

/** A key saved before a lock still counts; it can be removed, once asked. */
export function LockedKeyRemoveRow({ label, onRemove }: { readonly label: string; readonly onRemove: () => Promise<void> }) {
  const removing = useInstantSave()
  const [asking, setAsking] = useState(false)
  const busy = removing.phase === 'saving'
  return (
    <SettingRow
      label={LOCKED_KEY_LABEL} help={LOCKED_KEY_HELP} testId="locked-key-remove"
      control={(
        <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} disabled={busy} onClick={() => setAsking(true)}>
          {REMOVE}
        </Button>
      )}
    >
      <RefusedLine save={removing} />
      <RemoveSecretConfirm label={label} open={asking} busy={busy}
        onConfirm={() => { setAsking(false); void removing.run(onRemove) }} onCancel={() => setAsking(false)} />
    </SettingRow>
  )
}
