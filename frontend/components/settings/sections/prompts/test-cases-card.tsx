'use client'

/**
 * PRD-294 §4.5 (US-201) — the opened prompt's test cases: list, add, edit and delete. Each test runs every case.
 * A failed read says so with Retry, never an empty list.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { cn } from '@/lib/utils'

import { inputNamesFor } from './case-fields'
import { ADD_CASE, CASES_FAILED, CASES_LINE, CASES_TITLE, NO_CASES } from './copy'
import { usePromptCases } from './prompt-queries'
import { FailedLine, QuietLine } from './status-lines'
import { TestCaseForm } from './test-case-form'
import { TestCaseRow } from './test-case-row'

/** Which form is open: none (null), a new case (`NEW_CASE`), or the case with this id. */
type Editing = string | null

const NEW_CASE = 'new'

export interface TestCasesCardProps {
  readonly promptId: string
  readonly placeholders: readonly string[]
  readonly readOnly: boolean
}

export function TestCasesCard({ promptId, placeholders, readOnly }: TestCasesCardProps) {
  const cases = usePromptCases(promptId)
  const [editing, setEditing] = useState<Editing>(null)
  const rows = cases.data ?? []
  const names = inputNamesFor(rows, placeholders)
  const close = () => setEditing(null)
  return (
    <SettingsCard alwaysOpen title={CASES_TITLE} description={CASES_LINE} testId="prompt-cases">
      <div className="flex flex-col gap-2 py-3">
        {cases.isError && !cases.data && <FailedLine text={CASES_FAILED} onRetry={() => { void cases.refetch() }} testId="prompt-cases-failed" />}
        {cases.data && rows.length === 0 && <QuietLine text={NO_CASES} testId="prompt-cases-empty" />}
        <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0" aria-label={CASES_TITLE}>
          {rows.map((testCase) => (editing === testCase.id
            ? <li key={testCase.id} className="py-3"><TestCaseForm promptId={promptId} testCase={testCase} inputNames={names} onDone={close} /></li>
            : <TestCaseRow key={testCase.id} promptId={promptId} testCase={testCase} readOnly={readOnly} onEdit={() => setEditing(testCase.id)} />
          ))}
        </ul>
        {editing === NEW_CASE && <TestCaseForm promptId={promptId} testCase={null} inputNames={names} onDone={close} />}
        {!readOnly && cases.data && editing !== NEW_CASE && (
          <Button type="button" variant="outline" className={cn(OUTLINE_BUTTON, 'w-fit')} onClick={() => setEditing(NEW_CASE)}>{ADD_CASE}</Button>
        )}
      </div>
    </SettingsCard>
  )
}
