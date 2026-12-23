'use client'

/**
 * PRD-307 §10.1, §10.2 — the workspace's spending limit: a daily and a monthly amount, each with what is spent
 * against it, and whether work stops at the limit or the limit only warns. An empty box is no limit. The card says,
 * before anything is saved, that chat stops too, that the days and months are UTC, and how soon a change applies.
 * One part of the section's draft; someone who may not manage the workspace sees the same facts as text.
 */
import { useCallback, useState } from 'react'

import { SettingRow } from '@/components/settings/parts/setting-row'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { Choice } from '@/components/settings/sections/auto/controls'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { Input } from '@/components/ui/input'
import { NO_LIMIT, SPEND_PREFIX } from '../copy'
import type { BudgetChange, WorkspaceBudget } from './budget-api'
import { NO_EDITS, amountOf, budgetForm } from './budget-draft'
import type { BudgetEdits } from './budget-draft'
import {
  AT_LIMIT_LABEL, BUDGET_LINE, BUDGET_PART_LABEL, BUDGET_TITLE, DAILY_HELP, DAILY_LABEL, MONTHLY_FIRST, MONTHLY_HELP,
  MONTHLY_LABEL, NOT_AN_AMOUNT, ONLY_WARN, STOP_HELP, STOP_WORK, WARN_HELP, WHO_IS_TOLD, appliesLine, limitText, unpricedLine,
} from './copy'
import type { PeriodName } from './copy'
import { SpendMeter } from './spend-meter'

export const BUDGET_AREA_ID = 'workspace-budget'

const STOP = 'stop'
const WARN = 'warn'
const AT_LIMIT_OPTIONS = [{ value: STOP, label: STOP_WORK }, { value: WARN, label: ONLY_WARN }] as const
const NOTE_CLASS = 'm-0 text-[12.5px] leading-normal text-muted-foreground'

const ROWS: Readonly<Record<PeriodName, { readonly label: string; readonly help: string }>> = {
  day: { label: DAILY_LABEL, help: DAILY_HELP },
  month: { label: MONTHLY_LABEL, help: MONTHLY_HELP },
}

interface AmountRowProps {
  readonly name: PeriodName
  readonly budget: WorkspaceBudget
  readonly text: string
  readonly readOnly: boolean
  readonly onChange: (text: string) => void
}

/** One limit: its box, and under it what is spent against the saved limit. */
function AmountRow({ name, budget, text, readOnly, onChange }: AmountRowProps) {
  const limit = name === 'day' ? budget.daily_limit_usd : budget.monthly_limit_usd
  const wrong = amountOf(text) === undefined
  const control = (ids: RowIds) => (
    <span className="inline-flex items-center gap-2">
      <span className="text-[13px] text-muted-foreground">{SPEND_PREFIX}</span>
      <Input
        id={ids.controlId} value={text} inputMode="decimal" placeholder={NO_LIMIT} aria-describedby={ids.helpId}
        aria-invalid={wrong || undefined} onChange={(event) => onChange(event.target.value)}
        className="h-9 w-28 rounded-lg font-mono text-[13.5px]"
      />
      <span className="whitespace-nowrap text-[12.5px] text-muted-foreground">a {name}</span>
    </span>
  )
  return (
    <SettingRow
      label={ROWS[name].label} help={ROWS[name].help} testId={`budget-row-${name}`} readOnly={readOnly}
      value={limitText(limit, name) ?? NO_LIMIT} control={control}
    >
      {wrong && <p role="alert" className="m-0 text-[12.5px] text-foreground">{NOT_AN_AMOUNT}</p>}
      <SpendMeter name={name} period={name === 'day' ? budget.day : budget.month} limit={limit} hardStop={budget.hard_stop} />
    </SettingRow>
  )
}

interface AtLimitRowProps {
  readonly hardStop: boolean
  readonly readOnly: boolean
  readonly onChange: (hardStop: boolean) => void
}

function AtLimitRow({ hardStop, readOnly, onChange }: AtLimitRowProps) {
  return (
    <SettingRow
      label={AT_LIMIT_LABEL} help={hardStop ? STOP_HELP : WARN_HELP} testId="budget-row-at-limit" readOnly={readOnly}
      value={hardStop ? STOP_WORK : ONLY_WARN}
      control={(ids) => (
        <Choice ids={ids} options={AT_LIMIT_OPTIONS} value={hardStop ? STOP : WARN} onChange={(value) => onChange(value === STOP)} />
      )}
    />
  )
}

function useBudgetEdits(budget: WorkspaceBudget, onSave: (change: BudgetChange) => Promise<void>) {
  const [edits, setEdits] = useState<BudgetEdits>(NO_EDITS)
  const form = budgetForm(budget, edits)
  const edit = (change: BudgetEdits) => setEdits((now) => ({ ...now, ...change }))
  const clear = useCallback(() => setEdits(NO_EDITS), [])
  const save = async () => {
    if (form.change === null) return
    const sent = edits
    await onSave(form.change)
    setEdits((now) => editsSinceSave(now, sent))
  }
  return { form, edit, clear, save }
}

export interface BudgetCardProps {
  readonly budget: WorkspaceBudget
  readonly readOnly: boolean
  readonly onSave: (change: BudgetChange) => Promise<void>
}

export function BudgetCard({ budget, readOnly, onSave }: BudgetCardProps) {
  const { form, edit, clear, save } = useBudgetEdits(budget, onSave)
  useDraftPart({
    id: BUDGET_AREA_ID, area: BUDGET_AREA_ID, label: BUDGET_PART_LABEL, dirty: form.dirty && !readOnly,
    blocked: form.change === null ? NOT_AN_AMOUNT : null, save, discard: clear,
  })
  const unpriced = budget.month.unpriced_calls_count
  return (
    <SettingsCard alwaysOpen title={BUDGET_TITLE} description={BUDGET_LINE} unsaved={form.dirty && !readOnly} testId="budget-card">
      <AmountRow name="day" budget={budget} text={form.daily} readOnly={readOnly} onChange={(daily) => edit({ daily })} />
      <AmountRow name="month" budget={budget} text={form.monthly} readOnly={readOnly} onChange={(monthly) => edit({ monthly })} />
      {form.hasLimit && <AtLimitRow hardStop={form.hardStop} readOnly={readOnly} onChange={(hardStop) => edit({ hardStop })} />}
      <div className="flex flex-col gap-1.5 py-4" data-testid="budget-notes">
        {form.monthlyFirst && <p className={NOTE_CLASS} role="status" data-testid="budget-monthly-first">{MONTHLY_FIRST}</p>}
        {unpriced > 0 && <p className={NOTE_CLASS} data-testid="budget-unpriced">{unpricedLine(unpriced)}</p>}
        {!readOnly && <p className={NOTE_CLASS}>{WHO_IS_TOLD}</p>}
        {!readOnly && <p className={NOTE_CLASS}>{appliesLine(budget.applies_within_seconds)}</p>}
      </div>
    </SettingsCard>
  )
}
