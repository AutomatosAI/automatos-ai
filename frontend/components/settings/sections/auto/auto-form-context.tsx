'use client'

/**
 * PRD-293 US-404 — what every card of Auto's form shares: the read, the unsaved edits, whether the person may
 * only read, and the two acts on a row (edit it, reset it). `AutoRow` is one row: its value shown, its control,
 * and beside the label the "Changed" mark when a value is stored that is not the default, with Reset where a
 * reset can take it back. A reader's row is its value as text, with who can change it, and no Reset.
 */
import { createContext, useContext, type ReactNode } from 'react'

import { ChangedMark } from '@/components/shared/fold/chips'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import type { AutoSettingPath } from '@/lib/settings/auto-settings'
import { canReset, isChanged, shownValue } from './auto-values'
import type { AutoEdits, AutoRead, AutoValue } from './auto-values'
import { WHO_CAN_CHANGE, rowLabel } from './copy'

export interface AutoForm {
  readonly read: AutoRead
  readonly edits: AutoEdits
  readonly readOnly: boolean
  edit(path: AutoSettingPath, value: AutoValue): void
  /** Auto's model picked: its provider and model together. */
  pickModel(provider: string, modelId: string): void
  /** The model for dashboards picked: its provider and model together (PRD-300). */
  pickDashboardsModel(provider: string, modelId: string): void
  /** Drops these rows' edits: their values were changed elsewhere (PRD-307, a version of Auto's words made live). */
  forget(paths: readonly AutoSettingPath[]): void
  /** Takes the row back to its default and drops its edit; rejects when refused. */
  reset(path: AutoSettingPath): Promise<void>
}

const AutoFormContext = createContext<AutoForm | null>(null)

export const AutoFormProvider = AutoFormContext.Provider

/** The anchor of one of Auto's settings: what "Search settings" links to. */
export function autoAnchor(path: AutoSettingPath): string {
  return settingAnchor(WORKSPACE_CATEGORY, `orchestrator.${path}`)
}

export function useAutoForm(): AutoForm {
  const form = useContext(AutoFormContext)
  if (!form) throw new Error('useAutoForm must be used inside the Auto form')
  return form
}

/** What a row shows for `path`: its edit, else the value read. */
export function useShown(path: AutoSettingPath): AutoValue | undefined {
  const { read, edits } = useAutoForm()
  return shownValue(read, edits, path)
}

export interface AutoRowProps {
  readonly path: AutoSettingPath
  readonly help?: ReactNode
  /** The control, given the row's ids. */
  readonly control: (ids: RowIds) => ReactNode
  /** The value as words, for a reader. */
  readonly value: ReactNode
  /** Locks the row for an editor too (the thinking dial while its answer is not known). */
  readonly lockedReason?: string
  readonly children?: ReactNode
}

export function AutoRow({ path, help, control, value, lockedReason, children }: AutoRowProps) {
  const form = useAutoForm()
  const reset = useInstantSave()
  const label = rowLabel(path)
  const resettable = !form.readOnly && canReset(form.read, path)
  const marks = isChanged(form.read, path)
    ? <ChangedMark label={label} onReset={resettable ? () => { void reset.run(() => form.reset(path)) } : undefined} />
    : undefined
  return (
    <SettingRow
      label={label} help={help} marks={marks} control={control} value={value} readOnly={form.readOnly}
      lockedReason={form.readOnly ? WHO_CAN_CHANGE : lockedReason} testId={`auto-row-${path}`} id={autoAnchor(path)}
    >
      {children}
      <RefusedLine save={reset} />
    </SettingRow>
  )
}
