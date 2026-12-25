'use client'

/**
 * PRD-294 §4.5, D13 (US-207) — Test asks once, showing first what the run takes: the cases, the model calls, the
 * cost estimate (or why there is none yet) and where the answers come from. Start begins the run and opens its
 * result. A run of this prompt already queued or running is opened instead of a second one (the server answers
 * 409 then).
 */
import { useState } from 'react'

import {
  AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/shared/fold/chips'
import { listTestRuns, startTestRun, type PromptVersion } from '@/lib/api/system-prompts'

import { CANCEL, START, START_FAILED, START_TITLE, startLine } from './copy'
import { EstimateFacts } from './estimate-facts'
import { CONFLICT_STATUS, isRunActive, refusalSentence, statusOf } from './prompt-model'
import { useOpenRun, usePromptPlace } from './prompt-place'
import { useEstimate, useRefreshRuns } from './prompt-queries'

/** Starts a run of the draft; when one is already under way, its id instead. */
async function startOrFindRun(promptId: string, versionId: string): Promise<string> {
  try {
    return (await startTestRun(promptId, versionId)).id
  } catch (error) {
    if (statusOf(error) !== CONFLICT_STATUS) throw error
    const active = (await listTestRuns(promptId)).find((run) => isRunActive(run.state))
    if (!active) throw error
    return active.id
  }
}

interface BodyProps {
  readonly promptId: string
  readonly slug: string
  readonly version: PromptVersion
  readonly onClose: () => void
}

function StartBody({ promptId, slug, version, onClose }: BodyProps) {
  const estimate = useEstimate(promptId, version.id, true)
  const openRun = useOpenRun(slug)
  const refreshRuns = useRefreshRuns(promptId)
  const ownPrompt = usePromptPlace() !== null
  const [starting, setStarting] = useState(false)
  const [refused, setRefused] = useState<string | null>(null)
  const start = async () => {
    setStarting(true)
    setRefused(null)
    try {
      const runId = await startOrFindRun(promptId, version.id)
      void refreshRuns()
      onClose()
      openRun(runId)
    } catch (error) {
      setRefused(refusalSentence(error) ?? START_FAILED)
      setStarting(false)
    }
  }
  return (
    <>
      <AlertDialogHeader>
        <AlertDialogTitle className="font-serif text-[21px] font-medium leading-tight">{START_TITLE}</AlertDialogTitle>
        <AlertDialogDescription className="text-sm text-foreground">{startLine(version.version_number, ownPrompt)}</AlertDialogDescription>
      </AlertDialogHeader>
      <EstimateFacts estimate={estimate} />
      {refused && <p role="alert" className="m-0 text-[12.5px] text-destructive" data-testid="test-start-refused">{refused}</p>}
      <AlertDialogFooter className="gap-2">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onClose}>{CANCEL}</Button>
        <Button type="button" className={PART_BUTTON} disabled={!estimate.data || starting} onClick={() => { void start() }}>{START}</Button>
      </AlertDialogFooter>
    </>
  )
}

export interface TestStartDialogProps {
  readonly promptId: string
  readonly slug: string
  /** The draft to test; null: closed. */
  readonly version: PromptVersion | null
  readonly onClose: () => void
}

export function TestStartDialog({ promptId, slug, version, onClose }: TestStartDialogProps) {
  return (
    <AlertDialog open={version !== null} onOpenChange={(next) => { if (!next) onClose() }}>
      <AlertDialogContent data-testid="test-start-dialog">
        {version && <StartBody promptId={promptId} slug={slug} version={version} onClose={onClose} />}
      </AlertDialogContent>
    </AlertDialog>
  )
}
