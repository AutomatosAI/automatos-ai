'use client'

/**
 * WorkflowWidget Component for PRD-38.2 Extended Widgets
 *
 * Displays workflow execution status, steps, and provides control actions
 */

import { useMemo, useCallback, useState } from 'react'
import { Workflow, FileJson } from 'lucide-react'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { WidgetBase } from '../WidgetBase'
import { registerWidget } from '../registry'
import { WorkflowStatus } from './WorkflowStatus'
import { WorkflowSteps } from './WorkflowSteps'
import type {
  WidgetBaseProps,
  WorkflowWidgetData,
  WidgetDefinition,
} from '../types'
import { toast } from 'sonner'

export type WorkflowActionType = 'pause' | 'resume' | 'cancel'

const REFUSED: Readonly<Record<WorkflowActionType, string>> = {
  pause: 'The workflow was not paused',
  resume: 'The workflow was not resumed',
  cancel: 'The workflow was not cancelled',
}

export function WorkflowWidget({
  id,
  title,
  data,
  metadata,
  isActive,
  isLoading,
  error,
  onClose,
  onMaximize,
  onRefresh,
  onAction,
}: WidgetBaseProps<WorkflowWidgetData>) {
  const [actionInProgress, setActionInProgress] = useState<WorkflowActionType | null>(null)
  const [askingCancel, setAskingCancel] = useState(false)

  // Find current running step
  const currentStepIndex = useMemo(() => {
    return data.steps.findIndex((step) => step.status === 'running')
  }, [data.steps])

  // Dispatch a workflow control action through the onAction callback. A refusal is said, then rethrown to the caller.
  const dispatchAction = useCallback(
    async (actionType: WorkflowActionType) => {
      if (actionInProgress) return
      setActionInProgress(actionType)
      try {
        if (onAction) {
          const action = {
            id: `workflow-${actionType}`,
            label: actionType.charAt(0).toUpperCase() + actionType.slice(1),
            handler: async () => {},
          }
          await onAction(action)
        }
      } catch (error) {
        toast.error(REFUSED[actionType], { description: 'Try again in a moment.' })
        throw error
      } finally {
        setActionInProgress(null)
      }
    },
    [actionInProgress, onAction]
  )

  // Control handlers
  const handlePause = useCallback(() => {
    dispatchAction('pause').catch(() => undefined) // said in the toast
  }, [dispatchAction])

  const handleResume = useCallback(() => {
    dispatchAction('resume').catch(() => undefined) // said in the toast
  }, [dispatchAction])

  // Calculate completion percentage
  const completionPercent = useMemo(() => {
    if (data.steps.length === 0) return 0
    const completed = data.steps.filter(
      (s) => s.status === 'completed' || s.status === 'skipped'
    ).length
    return Math.round((completed / data.steps.length) * 100)
  }, [data.steps])

  // Display title
  const displayTitle = title || data.workflowName || 'Workflow'

  return (
    <WidgetBase
      title={displayTitle}
      icon={<Workflow className="h-4 w-4" />}
      metadata={metadata}
      isActive={isActive}
      isLoading={isLoading}
      error={error}
      onClose={onClose}
      onMaximize={onMaximize}
      onRefresh={onRefresh}
      customActions={
        data.variables
          ? [
              {
                label: 'View Variables',
                icon: <FileJson className="h-4 w-4 mr-2" />,
                onClick: () => {
                  toast.info(
                    <div className="font-mono text-xs max-h-40 overflow-auto">
                      <pre>{JSON.stringify(data.variables, null, 2)}</pre>
                    </div>,
                    { duration: 5000 }
                  )
                },
              },
            ]
          : undefined
      }
    >
      {/* PRD-315 8.5: a refused cancel keeps the question open. */}
      <DeleteConfirmation
        open={askingCancel}
        onOpenChange={setAskingCancel}
        title={`Cancel ${displayTitle}?`}
        description="It stops, and the steps that have not run yet do not run. This cannot be undone."
        confirmLabel="Cancel workflow"
        cancelLabel="Keep it"
        onConfirm={() => dispatchAction('cancel')}
      />
      <div className="flex flex-col h-full">
        {/* Status bar */}
        <WorkflowStatus
          status={data.status}
          currentStepIndex={currentStepIndex >= 0 ? currentStepIndex : undefined}
          totalSteps={data.steps.length}
          startedAt={data.startedAt}
          completedAt={data.completedAt}
          onPause={data.status === 'running' ? handlePause : undefined}
          onResume={data.status === 'paused' ? handleResume : undefined}
          onCancel={
            data.status === 'running' || data.status === 'paused'
              ? () => setAskingCancel(true)
              : undefined
          }
          actionInProgress={actionInProgress}
        />

        {/* Error display */}
        {data.error && (
          <div className="px-3 py-2 bg-destructive/10 border-b border-destructive/20">
            <p className="text-sm text-destructive dark:text-foreground">
              {data.error}
            </p>
          </div>
        )}

        {/* Steps list */}
        <WorkflowSteps steps={data.steps} className="flex-1" />

        {/* Footer with progress */}
        <div className="px-3 py-1.5 border-t border-border/30 bg-muted/20">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>
              {data.steps.filter((s) => s.status === 'completed').length} of{' '}
              {data.steps.length} steps completed
            </span>
            <span>{completionPercent}%</span>
          </div>
          {/* Progress bar */}
          <div className="mt-1 h-1 bg-muted rounded-full overflow-hidden">
            <div
              className="h-full bg-primary transition-all duration-300"
              style={{ width: `${completionPercent}%` }}
            />
          </div>
        </div>
      </div>
    </WidgetBase>
  )
}

/**
 * Widget definition for registry
 */
export const WorkflowWidgetDef: WidgetDefinition<WorkflowWidgetData> = {
  type: 'workflow',
  displayName: 'Workflow',
  description: 'Display workflow execution status and steps',
  icon: Workflow,
  component: WorkflowWidget,
  defaultSize: { width: 5, height: 5 },
  minSize: { width: 4, height: 3 },
  capabilities: ['refreshable', 'fullscreen'],
}

// Register the widget
registerWidget(WorkflowWidgetDef)
