'use client'

/**
 * PRD-294 §4.8 — the opened prompt's actions under its text: Save as draft (the section's Save: the text and the
 * note, as a new draft), Test and Make live (both on the newest draft, once its text is saved), and Compare.
 * While a test of this prompt is queued or running, Test shows that run instead of starting another.
 */
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { useDraft } from '@/components/shared/page/draft/draft-registry'

import { COMPARE, HIDE_COMPARE, MAKE_LIVE, NO_DRAFT_YET, SAVE_AS_DRAFT, SAVE_FIRST, SEE_RUNNING_TEST, TEST } from './copy'
import { QuietLine } from './status-lines'

export interface PromptActionsProps {
  /** The newest draft exists and the text on screen is saved. */
  readonly hasDraft: boolean
  readonly dirty: boolean
  readonly canCompare: boolean
  readonly comparing: boolean
  /** The address of this prompt's run that is queued or running, if one is. */
  readonly runningHref: string | null
  readonly onTest: () => void
  readonly onMakeLive: () => void
  readonly onCompare: () => void
}

function hintOf(dirty: boolean, hasDraft: boolean): string | null {
  if (dirty) return SAVE_FIRST
  return hasDraft ? null : NO_DRAFT_YET
}

export function PromptActions(props: PromptActionsProps) {
  const { hasDraft, dirty, canCompare, comparing, runningHref } = props
  const draft = useDraft()
  const canAct = hasDraft && !dirty
  const hint = hintOf(dirty, hasDraft)
  return (
    <div className="flex flex-col gap-2" data-testid="prompt-actions">
      <div className="flex flex-wrap gap-2">
        <Button type="button" className={PART_BUTTON} disabled={!dirty || draft.saving} onClick={() => { void draft.saveAll() }}>
          {SAVE_AS_DRAFT}
        </Button>
        {runningHref ? (
          <Button asChild variant="outline" className={OUTLINE_BUTTON}><Link href={runningHref}>{SEE_RUNNING_TEST}</Link></Button>
        ) : (
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={!canAct} onClick={props.onTest}>{TEST}</Button>
        )}
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={!canAct} onClick={props.onMakeLive}>{MAKE_LIVE}</Button>
        <Button
          type="button" variant="outline" className={OUTLINE_BUTTON} disabled={!canCompare}
          aria-pressed={comparing} onClick={props.onCompare}
        >
          {comparing ? HIDE_COMPARE : COMPARE}
        </Button>
      </div>
      {hint && <QuietLine text={hint} testId="prompt-actions-hint" />}
    </div>
  )
}
