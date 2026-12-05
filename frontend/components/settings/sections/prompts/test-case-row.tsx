'use client'

/**
 * PRD-294 §4.5 (US-201) — one test case in the list: its name, a starter mark, how many checks it has, and Edit
 * and Delete. Delete asks first, with a box to tick.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON, StateChip } from '@/components/settings/parts/chips'
import { ConfirmWithTick } from '@/components/settings/parts/confirm-with-tick'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { deleteTestCase, type PromptTestCase } from '@/lib/api/system-prompts'

import { CASE_NOT_DELETED, DELETE, EDIT, STARTER_MARK, checksCount, deleteCaseWords } from './copy'
import { useRefreshPrompt } from './prompt-queries'

function checksOf(testCase: PromptTestCase): number {
  return testCase.must_contain.length + testCase.must_not_contain.length + (testCase.expectation ? 1 : 0)
}

export interface TestCaseRowProps {
  readonly promptId: string
  readonly testCase: PromptTestCase
  readonly readOnly: boolean
  /** Another case's form holds input not yet saved: Edit waits. */
  readonly editHeld?: boolean
  readonly onEdit: () => void
}

export function TestCaseRow({ promptId, testCase, readOnly, editHeld = false, onEdit }: TestCaseRowProps) {
  const [asking, setAsking] = useState(false)
  const save = useInstantSave()
  const refresh = useRefreshPrompt(promptId)
  const confirmed = async () => {
    const done = await save.run(async () => {
      await deleteTestCase(promptId, testCase.id)
      await refresh()
    }, CASE_NOT_DELETED)
    if (done) setAsking(false)
  }
  return (
    <li className="flex flex-wrap items-center gap-3 py-3" data-testid={`test-case-${testCase.id}`}>
      <div className="flex min-w-[12rem] flex-1 flex-col gap-0.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-foreground">{testCase.name}</span>
          {testCase.seeded && <StateChip tone="resting">{STARTER_MARK}</StateChip>}
        </div>
        <span className="text-[12.5px] text-muted-foreground">{checksCount(checksOf(testCase))}</span>
      </div>
      {!readOnly && (
        <div className="flex gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={editHeld} onClick={onEdit}>{EDIT}</Button>
          <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} onClick={() => { save.reset(); setAsking(true) }}>
            {DELETE}
          </Button>
        </div>
      )}
      <ConfirmWithTick
        open={asking} words={deleteCaseWords(testCase.name)} busy={save.phase === 'saving'} refused={save.refused}
        onConfirm={() => { void confirmed() }} onCancel={() => setAsking(false)}
      />
    </li>
  )
}
