'use client'

/**
 * PRD-294 §4.4, §4.5, §4.8 (US-205, US-207) — the one dialog of Make live, Roll back and Reset to default: what
 * happens, and a required one-line reason of at most `REASON_MAX_CHARS` characters, with a counter. Make live shows
 * the latest test run on that exact version, or says plainly there is none (or none that finished): the server
 * then records the change as made live without a test, with this reason (D18). Where the install asks for a passing
 * test first (PRD-307), it says that instead, and the server refuses. It asks once; Cancel changes nothing.
 */
import { useId, useState } from 'react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/shared/fold/chips'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { REASON_MAX_CHARS, makeLive, resetToDefault, rollBack, type PromptVersion } from '@/lib/api/system-prompts'

import { CANCEL, NOT_CHANGED, REASON_HELP, REASON_LABEL, reasonCount } from './copy'
import { LatestRunNote } from './latest-run-note'
import { usePromptPlace } from './prompt-place'
import { useRefreshPrompts } from './prompt-queries'
import { reasonWordsOf, type ReasonTarget } from './reason-target'

function send(promptId: string, target: ReasonTarget, reason: string): Promise<PromptVersion> {
  if (target.action === 'make_live') return makeLive(promptId, target.version.id, reason)
  if (target.action === 'roll_back') return rollBack(promptId, target.version.id, reason)
  return resetToDefault(promptId, reason)
}

interface BodyProps {
  readonly promptId: string
  readonly target: ReasonTarget
  readonly liveNumber: number | null
  readonly needsPassingTest: boolean
  readonly onClose: () => void
}

function ReasonBody({ promptId, target, liveNumber, needsPassingTest, onClose }: BodyProps) {
  const [reason, setReason] = useState('')
  const save = useInstantSave()
  const refresh = useRefreshPrompts()
  const place = usePromptPlace()
  const fieldId = useId()
  const words = reasonWordsOf(target, liveNumber)
  const trimmed = reason.trim()
  const fits = trimmed.length > 0 && trimmed.length <= REASON_MAX_CHARS
  const confirm = async () => {
    const done = await save.run(async () => {
      const live = await send(promptId, target, trimmed)
      place?.onLive(live.content)
      await refresh()
    }, NOT_CHANGED)
    if (done) onClose()
  }
  return (
    <>
      <AlertDialogHeader>
        <AlertDialogTitle className="font-serif text-[21px] font-medium leading-tight">{words.title}</AlertDialogTitle>
        <AlertDialogDescription className="text-sm text-foreground">{words.line}</AlertDialogDescription>
      </AlertDialogHeader>
      {target.action === 'make_live' && <LatestRunNote version={target.version} needsPassingTest={needsPassingTest} />}
      <div className="flex flex-col gap-1.5">
        <label htmlFor={fieldId} className="text-[13px] font-medium text-foreground">{REASON_LABEL}</label>
        <Input id={fieldId} value={reason} maxLength={REASON_MAX_CHARS} onChange={(event) => setReason(event.target.value)} />
        <div className="flex justify-between gap-3 text-[12px] text-muted-foreground">
          <span>{REASON_HELP}</span>
          <span data-testid="reason-count" className={trimmed.length > REASON_MAX_CHARS ? 'text-destructive' : undefined}>
            {reasonCount(reason.length, REASON_MAX_CHARS)}
          </span>
        </div>
      </div>
      {save.refused && <p role="alert" className="m-0 text-[12.5px] text-destructive" data-testid="reason-refused">{save.refused}</p>}
      <AlertDialogFooter className="gap-2">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
        <Button type="button" className={PART_BUTTON} disabled={!fits || save.phase === 'saving'} onClick={() => { void confirm() }}>
          {words.confirm}
        </Button>
      </AlertDialogFooter>
    </>
  )
}

export interface ReasonDialogProps {
  readonly promptId: string
  /** What the dialog asks about; null: closed. */
  readonly target: ReasonTarget | null
  readonly liveNumber: number | null
  /** The install makes a draft live only after a test in which every case passed (PRD-307): Make live says so. */
  readonly needsPassingTest?: boolean
  readonly onClose: () => void
}

export function ReasonDialog({ promptId, target, liveNumber, needsPassingTest = false, onClose }: ReasonDialogProps) {
  return (
    <AlertDialog open={target !== null} onOpenChange={(next) => { if (!next) onClose() }}>
      <AlertDialogContent data-testid="reason-dialog">
        {target && (
          <ReasonBody
            promptId={promptId} target={target} liveNumber={liveNumber} needsPassingTest={needsPassingTest} onClose={onClose}
          />
        )}
      </AlertDialogContent>
    </AlertDialog>
  )
}
