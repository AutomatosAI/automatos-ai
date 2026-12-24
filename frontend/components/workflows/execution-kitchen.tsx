'use client'

import { useState } from 'react'
import { BookOpen } from 'lucide-react'
import { toast } from 'sonner'

import { EmptyState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { ExecutionHeader, PLAYBOOK_RUN_LEDE, PlaybookRunState } from '@/components/workflows/execution-header'
import { cn } from '@/lib/utils'
import { PlaybookRunOutput } from './playbook-run-output'
import { PlaybookStepProgress, type PlaybookStepResult } from './playbook-step-progress'
import type { PlaybookRunStepDef } from './playbook-step-rows'
import { usePlaybookRun } from './use-playbook-run'

/** The room left under the app's own header: the viewer never takes more than one screen (PRD-315 2.32). */
const FRAME_HEIGHT = 'h-[calc(100dvh-6rem)] md:h-[calc(100dvh-8.5rem)]'
/** The page's name until the run says which Playbook it is of. */
const UNNAMED_RUN = 'Playbook run'
const NO_RESULTS: PlaybookStepResult[] = []

type StepProgressStatus = 'pending' | 'running' | 'completed' | 'failed'

function stepProgressStatus(status: string | undefined): StepProgressStatus {
  return status === 'completed' || status === 'failed' || status === 'running' ? status : 'pending'
}

interface ExecutionKitchenProps {
  readonly onBack: () => void
  readonly recipeExecutionId: string
  readonly recipeId: string
  readonly recipeSteps?: PlaybookRunStepDef[]
  /** The small line above the name, where the page that opens the viewer wants one. */
  readonly eyebrow?: string
}

/** The page of one Playbook run: its steps and what they produced, kept up to date until it finishes. */
export function ExecutionKitchen({ onBack, recipeExecutionId, recipeId, recipeSteps, eyebrow }: ExecutionKitchenProps) {
  const [isFullscreen, setIsFullscreen] = useState(false)
  const { run, isRunning, missing, unreadable, cancel } = usePlaybookRun(recipeId, recipeExecutionId)

  const handleCancel = async () => {
    try {
      await cancel()
    } catch (err) {
      console.error('Failed to cancel:', err)
      toast.error('The run could not be cancelled. Try again.')
    }
  }

  if (missing) {
    return (
      <EmptyState
        icon={BookOpen}
        title="This run could not be found"
        description="It may have been deleted with its Playbook, or the link may be from another workspace."
        action={<Button onClick={onBack}>Back</Button>}
      />
    )
  }

  return (
    <div data-testid="execution-frame" className={cn('flex flex-col theater-bg', isFullscreen ? 'fixed inset-0 z-50 h-[100dvh] bg-background' : FRAME_HEIGHT)}>
      <ExecutionHeader
        title={run?.recipe_name || UNNAMED_RUN}
        lede={PLAYBOOK_RUN_LEDE}
        eyebrow={eyebrow}
        onBack={onBack}
        isFullscreen={isFullscreen}
        onToggleFullscreen={() => setIsFullscreen(!isFullscreen)}
      >
        <PlaybookRunState status={run?.status} isRunning={isRunning} onCancel={handleCancel} />
      </ExecutionHeader>

      <div className="shrink-0 max-h-[50%] overflow-y-auto px-6 py-4">
        <PlaybookStepProgress
          currentStep={run?.current_step || 0}
          totalSteps={run?.total_steps || recipeSteps?.length || 0}
          status={stepProgressStatus(run?.status)}
          stepResults={run?.step_results || NO_RESULTS}
          steps={recipeSteps}
          recipeId={recipeId}
          executionId={recipeExecutionId}
        />
      </div>

      <div className="flex-1 flex flex-col px-6 pb-6 min-h-0">
        <PlaybookRunOutput run={run} unreadable={unreadable} />
      </div>
    </div>
  )
}
