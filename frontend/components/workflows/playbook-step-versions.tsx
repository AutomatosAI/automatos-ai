'use client'

/**
 * PRD-307 §4.3 — "Versions and tests" for the steps of a saved Playbook, in the Playbook editor (Classic and Studio
 * open the same one).
 *
 * A step has it once it is saved with a prompt: a new step has no history yet, and a document step has no prompt. The
 * dialog starts with what is typed in the step and not saved yet. When a version goes live there, the Playbook itself
 * has changed: the editor's step takes the new words, so its Save does not put the old ones back, and as the editor
 * closes the library is told to read again.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import type { UseFormReturn } from 'react-hook-form'

import { STEP_NOTE } from '@/components/prompts/copy'
import { VersionsAndTests } from '@/components/prompts/versions-and-tests'
import { stepTarget } from '@/lib/api/workspace-prompts'
import type { PlaybookFormStep, PlaybookFormValues } from './create-playbook-modal'

type WordsByStep = Readonly<Record<string, string>>

const NOTHING_LIVE: WordsByStep = Object.freeze({})

/** What the steps need to open their versions: the Playbook's number and each step's saved words. */
export interface StepVersionsSource {
  readonly playbookRowId: number
  readonly savedWords: WordsByStep
  /** Other words of the step went live. */
  onLive(stepId: string, words: string): void
}

export interface StepVersionsArgs {
  /** The Playbook's number; undefined for a new one, and for one whose steps are not the workspace's to change. */
  readonly playbookRowId: number | undefined
  /** The Playbook as the editor opened it. */
  readonly initialData: PlaybookFormValues | undefined
  readonly methods: Pick<UseFormReturn<PlaybookFormValues>, 'getValues' | 'setValue'>
}

/** The saved prompts of the Playbook's agent steps, by step; a step whose id another has too cannot be told from it. */
function wordsOf(steps: readonly PlaybookFormStep[]): WordsByStep {
  const named = (id: string) => steps.filter((step) => step.step_id === id).length
  const prompts = steps.filter((step) => !step.type && step.prompt_template.trim() && named(step.step_id) === 1)
  return Object.fromEntries(prompts.map((step) => [step.step_id, step.prompt_template]))
}

export function useStepVersions({ playbookRowId, initialData, methods }: StepVersionsArgs) {
  const [live, setLive] = useState<WordsByStep>(NOTHING_LIVE)
  useEffect(() => { setLive(NOTHING_LIVE) }, [initialData])
  const onLive = useCallback((stepId: string, words: string) => {
    setLive((previous) => ({ ...previous, [stepId]: words }))
    const steps = methods.getValues('steps')
    methods.setValue('steps', steps.map((step) => (step.step_id === stepId ? { ...step, prompt_template: words } : step)))
  }, [methods])
  const source = useMemo<StepVersionsSource | undefined>(() => {
    if (playbookRowId === undefined || !initialData) return undefined
    return { playbookRowId, savedWords: { ...wordsOf(initialData.steps), ...live }, onLive }
  }, [playbookRowId, initialData, live, onLive])
  return { source, changed: Object.keys(live).length > 0 }
}

/** The button under a saved step's prompt; nothing for a step that has no words of its own saved. */
export function StepVersions({ source, step }: { readonly source: StepVersionsSource | undefined; readonly step: PlaybookFormStep }) {
  const saved = source?.savedWords[step.step_id]
  if (!source || saved === undefined) return null
  return (
    <VersionsAndTests
      className="mt-2" kind="playbook_step" target={stepTarget(source.playbookRowId, step.step_id)} dialogNote={STEP_NOTE}
      unsavedWords={step.prompt_template !== saved && step.prompt_template.trim() ? step.prompt_template : null}
      onChanged={(words) => source.onLive(step.step_id, words)}
    />
  )
}
