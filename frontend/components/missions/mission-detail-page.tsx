'use client'

import { useCallback, useMemo, useState } from 'react'
import { useRouter } from 'next/navigation'
import { ArrowLeft, Pause, Play, X, Eye, Target, Check, XCircle, Save, RefreshCw, RotateCcw, Package } from 'lucide-react'
import Link from 'next/link'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { PageHeader, ErrorState } from '@/components/shared'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from '@/components/ui/sheet'
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from '@/components/ui/resizable'
// StatsBar removed — stats visible in budget bar + task nodes
import { MissionBudgetBar } from './mission-budget-bar'
import { MissionDAGCanvas } from './mission-dag-canvas'
import { MissionActivityFeed } from './mission-activity-feed'
import { TaskInspector } from './task-inspector'
import { MissionResultsPanel } from './mission-results-panel'
import { MissionFieldPanel } from './mission-field-panel'
import { MissionDeliverablesPanel } from './mission-deliverables-panel'
import { approveBody, BUDGET_MIN_TOKENS } from './approve-body'
import { useIsBelowWidth } from '@/hooks/use-below-width'
import { useMission, usePauseMission, useResumeMission, useCancelMission, useApproveMission, useRejectMission, useSaveAsRoutine, useReplanMission, useRerunMission } from '@/hooks/use-missions-api'
import { useMissionStore } from '@/stores/mission-store'
import type { MissionDetailResponse, TaskResponse } from '@/types/missions'
import { computeMissionStats, TERMINAL_RUN_STATES } from '@/types/missions'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Brain } from 'lucide-react'
import { toast } from 'sonner'

interface MissionDetailPageProps {
  missionId: string
}

/**
 * Short display title for the header: an explicit config name wins, else the
 * goal's first sentence-ish clause, hard-capped at 90 chars so a full mission
 * brief never becomes the page headline. The complete goal stays visible in
 * the mission Overview.
 */
function missionDisplayTitle(goal: string, config?: Record<string, unknown>): string {
  const configured = config?.name
  if (typeof configured === 'string' && configured.trim()) return configured.trim()
  const trimmed = (goal || '').trim()
  const firstStop = trimmed.search(/[.:!?]\s/)
  const clause = firstStop > 15 ? trimmed.slice(0, firstStop) : trimmed
  return clause.length > 90 ? `${clause.slice(0, 90).trimEnd()}…` : clause
}

const MOBILE_BREAKPOINT_PX = 768

type DetailTab = 'activity' | 'field' | 'deliverables'
type MobilePane = 'dag' | 'details'

interface MissionDetailPaneProps {
  missionId: string
  mission: MissionDetailResponse
  isTerminal: boolean
  rightTab: DetailTab
  onRightTabChange: (tab: DetailTab) => void
}

function MissionDetailPane({
  missionId,
  mission,
  isTerminal,
  rightTab,
  onRightTabChange,
}: MissionDetailPaneProps) {
  const tabClass = (active: boolean) =>
    cn(
      'px-2.5 py-1 text-xs font-medium rounded-md transition-colors',
      active ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground',
    )

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <div className="p-3 border-b border-border flex items-center gap-1 shrink-0">
        <button
          type="button"
          onClick={() => onRightTabChange('activity')}
          className={tabClass(rightTab === 'activity')}
        >
          {isTerminal ? 'Results' : 'Activity'}
        </button>
        <button
          type="button"
          onClick={() => onRightTabChange('deliverables')}
          className={cn(tabClass(rightTab === 'deliverables'), 'flex items-center gap-1')}
        >
          <Package className="w-3 h-3" />
          Deliverables
        </button>
        <button
          type="button"
          onClick={() => onRightTabChange('field')}
          className={cn(tabClass(rightTab === 'field'), 'flex items-center gap-1')}
        >
          <Brain className="w-3 h-3" />
          Field
        </button>
      </div>
      {rightTab === 'field' ? (
        <MissionFieldPanel missionId={missionId} className="flex-1 min-h-0 overflow-y-auto" />
      ) : rightTab === 'deliverables' ? (
        <MissionDeliverablesPanel missionId={missionId} className="flex-1 min-h-0 overflow-y-auto" />
      ) : isTerminal ? (
        <MissionResultsPanel mission={mission} className="flex-1 min-h-0 overflow-y-auto" />
      ) : (
        <MissionActivityFeed events={mission.recent_events} className="flex-1 min-h-0 overflow-y-auto" />
      )}
    </div>
  )
}

interface MissionWorkspacePanelsProps {
  missionId: string
  mission: MissionDetailResponse
  isTerminal: boolean
  isMobile: boolean
  selectedTaskId: string | null
  selectedTask: TaskResponse | null
  rightTab: DetailTab
  onRightTabChange: (tab: DetailTab) => void
  onTaskSelect: (taskId: string) => void
  onCloseInspector: () => void
}

function MissionWorkspacePanels({
  missionId,
  mission,
  isTerminal,
  isMobile,
  selectedTaskId,
  selectedTask,
  rightTab,
  onRightTabChange,
  onTaskSelect,
  onCloseInspector,
}: MissionWorkspacePanelsProps) {
  const [mobilePane, setMobilePane] = useState<MobilePane>('dag')
  const dagMode = mission.state === 'awaiting_approval' ? 'plan' : 'execution'

  if (isMobile) {
    return (
      <div className="flex flex-col h-full min-h-0" data-testid="mission-mobile-layout">
        <div
          role="tablist"
          aria-label="Mission view"
          className="flex items-center gap-1 p-2 border-b border-border bg-background shrink-0"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mobilePane === 'dag'}
            onClick={() => setMobilePane('dag')}
            className={cn(
              'flex-1 px-3 py-1.5 text-xs font-medium rounded-md transition-colors',
              mobilePane === 'dag'
                ? 'bg-muted text-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            DAG
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mobilePane === 'details'}
            onClick={() => setMobilePane('details')}
            className={cn(
              'flex-1 px-3 py-1.5 text-xs font-medium rounded-md transition-colors',
              mobilePane === 'details'
                ? 'bg-muted text-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {isTerminal ? 'Results & Details' : 'Activity & Details'}
          </button>
        </div>

        <div className="flex-1 min-h-0 w-full">
          {mobilePane === 'dag' ? (
            <MissionDAGCanvas
              tasks={mission.tasks}
              mode={dagMode}
              selectedTaskId={selectedTaskId}
              onTaskSelect={onTaskSelect}
              className="h-full min-h-[360px] w-full"
            />
          ) : (
            <MissionDetailPane
              missionId={missionId}
              mission={mission}
              isTerminal={isTerminal}
              rightTab={rightTab}
              onRightTabChange={onRightTabChange}
            />
          )}
        </div>

        <Sheet open={Boolean(selectedTask)} onOpenChange={(open) => { if (!open) onCloseInspector() }}>
          <SheetContent
            side="bottom"
            className="w-full max-w-full max-h-[85vh] p-0 rounded-t-2xl overflow-hidden [&>button:last-child]:hidden"
          >
            <SheetTitle className="sr-only">{selectedTask?.title ?? 'Task inspector'}</SheetTitle>
            <SheetDescription className="sr-only">Task execution details</SheetDescription>
            {selectedTask && (
              <TaskInspector
                task={selectedTask}
                onClose={onCloseInspector}
                className="w-full max-w-full border-0 rounded-none shadow-none max-h-[85vh]"
              />
            )}
          </SheetContent>
        </Sheet>
      </div>
    )
  }

  return (
    <ResizablePanelGroup direction="horizontal" className="h-full">
      <ResizablePanel defaultSize={60} minSize={30}>
        <div className="relative h-full">
          <MissionDAGCanvas
            tasks={mission.tasks}
            mode={dagMode}
            selectedTaskId={selectedTaskId}
            onTaskSelect={onTaskSelect}
            className="h-full"
          />

          {selectedTask && (
            <TaskInspector
              task={selectedTask}
              onClose={onCloseInspector}
              className="absolute top-4 right-4 w-80 max-h-[80%] z-10"
            />
          )}
        </div>
      </ResizablePanel>

      <ResizableHandle withHandle />

      <ResizablePanel defaultSize={isTerminal ? 50 : 40} minSize={25}>
        <MissionDetailPane
          missionId={missionId}
          mission={mission}
          isTerminal={isTerminal}
          rightTab={rightTab}
          onRightTabChange={onRightTabChange}
        />
      </ResizablePanel>
    </ResizablePanelGroup>
  )
}

export function MissionDetailPage({ missionId }: MissionDetailPageProps) {
  const router = useRouter()
  const { data: mission, isLoading, isError, error, refetch } = useMission(missionId)
  const isMobile = useIsBelowWidth(MOBILE_BREAKPOINT_PX, false)
  const { selectedTaskId, setSelectedTaskId } = useMissionStore()

  const pauseMutation = usePauseMission()
  const resumeMutation = useResumeMission()
  const cancelMutation = useCancelMission()
  const approveMutation = useApproveMission()
  const rejectMutation = useRejectMission()

  const saveAsRoutineMutation = useSaveAsRoutine()
  const replanMutation = useReplanMission()
  const rerunMutation = useRerunMission()

  const [rightTab, setRightTab] = useState<'activity' | 'field' | 'deliverables'>('activity')
  const [showRejectInput, setShowRejectInput] = useState(false)
  const [rejectFeedback, setRejectFeedback] = useState('')
  const [showReplan, setShowReplan] = useState(false)
  const [replanNotes, setReplanNotes] = useState('')
  const [maxConcurrentOverride, setMaxConcurrentOverride] = useState<string | null>(null)
  // F165: the approve route takes a token budget; plan edits go to the plan route first.
  const [tokenBudgetOverride, setTokenBudgetOverride] = useState('')
  const [showSaveRoutine, setShowSaveRoutine] = useState(false)
  const [routineName, setRoutineName] = useState('')
  const [routineDescription, setRoutineDescription] = useState('')
  const [routineTags, setRoutineTags] = useState('')

  const stats = useMemo(
    () => (mission ? computeMissionStats(mission) : null),
    [mission],
  )

  const selectedTask = useMemo(
    () => mission?.tasks.find((t) => t.id === selectedTaskId) ?? null,
    [mission, selectedTaskId],
  )

  const handleTaskSelect = useCallback(
    (taskId: string) => setSelectedTaskId(taskId),
    [setSelectedTaskId],
  )

  const handleCloseInspector = useCallback(
    () => setSelectedTaskId(null),
    [setSelectedTaskId],
  )

  const formatElapsed = (ms: number) => {
    const minutes = Math.floor(ms / 60_000)
    if (minutes < 60) return `${minutes}m`
    const hours = Math.floor(minutes / 60)
    return `${hours}h ${minutes % 60}m`
  }

  if (isLoading) {
    return (
      <div className="space-y-6 p-6">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-20 w-full" />
        <Skeleton className="h-96 w-full" />
      </div>
    )
  }

  // Only when there is no mission to show: a failed 10s poll keeps the loaded mission on screen.
  if (!mission) {
    return (
      <div className="space-y-4 p-4 md:p-6">
        <Link
          href="/assignments?tab=missions"
          className="inline-flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Missions
        </Link>
        <ErrorState
          title={isError ? 'Unable to load mission' : 'Mission not found'}
          error={isError ? error : undefined}
          description={isError ? undefined : 'This mission could not be found or is no longer available.'}
          onRetry={() => void refetch()}
        />
      </div>
    )
  }

  const isTerminal = (TERMINAL_RUN_STATES as readonly string[]).includes(mission.state)

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="p-4 md:p-6 border-b border-border space-y-4">
        {/* Back link */}
        <Link
          href="/assignments?tab=missions"
          className="inline-flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Missions
        </Link>

        {/* Title row */}
        <PageHeader
          title="Mission"
          titleAccent={missionDisplayTitle(mission.goal, mission.config as Record<string, unknown>)}
          eyebrow={`Operations · mission ${missionId.slice(0, 8)}`}
          lede={
            [
              mission.state,
              stats ? `${stats.tasksDone}/${stats.taskCount} tasks` : null,
              stats && stats.elapsedMs > 0 ? `${formatElapsed(stats.elapsedMs)} elapsed` : null,
            ]
              .filter(Boolean)
              .join(' · ')
          }
          actions={
            <div className="flex items-center gap-2 shrink-0">
            {mission.state === 'running' && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => pauseMutation.mutate(missionId, {
                  onError: (err) => toast.error(err.message),
                })}
                disabled={pauseMutation.isLoading}
              >
                <Pause className="w-3.5 h-3.5 mr-1.5" />
                Pause
              </Button>
            )}
            {mission.state === 'paused' && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => resumeMutation.mutate(missionId, {
                  onError: (err) => toast.error(err.message),
                })}
                disabled={resumeMutation.isLoading}
              >
                <Play className="w-3.5 h-3.5 mr-1.5" />
                Resume
              </Button>
            )}
            {!isTerminal && (
              <Button
                variant="outline"
                size="sm"
                className="text-destructive border-destructive/30"
                onClick={() => cancelMutation.mutate(missionId, {
                  onError: (err) => toast.error(err.message),
                })}
                disabled={cancelMutation.isLoading}
              >
                <X className="w-3.5 h-3.5 mr-1.5" />
                Cancel
              </Button>
            )}
            {mission.state === 'completed' && (
              <Dialog open={showSaveRoutine} onOpenChange={setShowSaveRoutine}>
                <DialogTrigger asChild>
                  <Button variant="outline" size="sm">
                    <Save className="w-3.5 h-3.5 mr-1.5" />
                    Save as Routine
                  </Button>
                </DialogTrigger>
                <DialogContent className="sm:max-w-md">
                  <DialogHeader>
                    <DialogTitle>Save as Routine</DialogTitle>
                    <DialogDescription>
                      Save this mission&apos;s task structure as a reusable routine template.
                    </DialogDescription>
                  </DialogHeader>
                  <div className="space-y-4 py-2">
                    <div className="space-y-2">
                      <Label htmlFor="routine-name">Name</Label>
                      <Input
                        id="routine-name"
                        placeholder="e.g. Weekly Research Report"
                        value={routineName}
                        onChange={(e) => setRoutineName(e.target.value)}
                        maxLength={255}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label htmlFor="routine-description">Description (optional)</Label>
                      <Textarea
                        id="routine-description"
                        placeholder="Describe what this routine does..."
                        value={routineDescription}
                        onChange={(e) => setRoutineDescription(e.target.value)}
                        rows={3}
                        maxLength={2000}
                      />
                    </div>
                    <div className="space-y-2">
                      <Label htmlFor="routine-tags">Tags (optional, comma-separated)</Label>
                      <Input
                        id="routine-tags"
                        placeholder="research, report, weekly"
                        value={routineTags}
                        onChange={(e) => setRoutineTags(e.target.value)}
                      />
                    </div>
                  </div>
                  <DialogFooter>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setShowSaveRoutine(false)}
                    >
                      Cancel
                    </Button>
                    <Button
                      size="sm"
                      disabled={!routineName.trim() || saveAsRoutineMutation.isLoading}
                      onClick={() => {
                        const tags = routineTags
                          .split(',')
                          .map((t) => t.trim())
                          .filter(Boolean)

                        saveAsRoutineMutation.mutate(
                          {
                            id: missionId,
                            body: {
                              name: routineName.trim(),
                              description: routineDescription.trim() || undefined,
                              tags: tags.length > 0 ? tags : undefined,
                            },
                          },
                          {
                            onSuccess: (data) => {
                              toast.success(
                                `Routine "${data.name}" saved (${data.task_count} tasks)`,
                              )
                              setShowSaveRoutine(false)
                              setRoutineName('')
                              setRoutineDescription('')
                              setRoutineTags('')
                            },
                            onError: (err) => toast.error(err.message),
                          },
                        )
                      }}
                    >
                      {saveAsRoutineMutation.isLoading ? 'Saving...' : 'Save Routine'}
                    </Button>
                  </DialogFooter>
                </DialogContent>
              </Dialog>
            )}

            {/* Replan — failed or cancelled missions */}
            {(mission.state === 'failed' || mission.state === 'cancelled') && (
              <Dialog open={showReplan} onOpenChange={setShowReplan}>
                <DialogTrigger asChild>
                  <Button variant="outline" size="sm">
                    <RotateCcw className="w-3.5 h-3.5 mr-1.5" />
                    Replan
                  </Button>
                </DialogTrigger>
                <DialogContent className="sm:max-w-md">
                  <DialogHeader>
                    <DialogTitle>Replan Mission</DialogTitle>
                    <DialogDescription>
                      Generate new tasks for the failed parts of this mission.
                      Completed work is preserved.
                    </DialogDescription>
                  </DialogHeader>
                  <div className="space-y-2 py-2">
                    <Label htmlFor="replan-notes">Guidance (optional)</Label>
                    <Textarea
                      id="replan-notes"
                      placeholder="Any notes for the replanner, e.g. 'use a different approach for step 3'..."
                      value={replanNotes}
                      onChange={(e) => setReplanNotes(e.target.value)}
                      rows={3}
                    />
                  </div>
                  <DialogFooter>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setShowReplan(false)}
                    >
                      Cancel
                    </Button>
                    <Button
                      size="sm"
                      disabled={replanMutation.isLoading}
                      onClick={() =>
                        replanMutation.mutate(
                          {
                            id: missionId,
                            notes: replanNotes.trim() || undefined,
                          },
                          {
                            onSuccess: () => {
                              toast.success('Mission replanned — new tasks generated')
                              setShowReplan(false)
                              setReplanNotes('')
                            },
                            onError: (err) => toast.error(err.message),
                          },
                        )
                      }
                    >
                      {replanMutation.isLoading ? 'Replanning...' : 'Replan'}
                    </Button>
                  </DialogFooter>
                </DialogContent>
              </Dialog>
            )}

            {/* Re-run — any terminal mission */}
            {isTerminal && (
              <Button
                variant="outline"
                size="sm"
                disabled={rerunMutation.isLoading}
                onClick={() =>
                  rerunMutation.mutate(
                    {
                      goal: mission.goal,
                      config: mission.config ?? undefined,
                    },
                    {
                      onSuccess: (newMission) => {
                        toast.success('New mission created from same goal')
                        router.push(`/missions/${newMission.id}` as any)
                      },
                      onError: (err) => toast.error(err.message),
                    },
                  )
                }
              >
                <RefreshCw className="w-3.5 h-3.5 mr-1.5" />
                {rerunMutation.isLoading ? 'Creating...' : 'Re-run'}
              </Button>
            )}
            </div>
          }
        />

        {/* Stats are shown inline on the budget bar and task nodes */}

        {/* Budget bar */}
        {mission.token_budget_estimate != null && mission.token_budget_estimate > 0 && (
          <MissionBudgetBar
            tokensUsed={mission.tokens_used}
            tokenBudgetEstimate={mission.token_budget_estimate}
            missionState={mission.state}
            stopDetail={mission.stop_detail}
            onResume={() => resumeMutation.mutate(missionId, {
              onSuccess: () => toast.success('Mission resumed'),
              onError: (err) => toast.error(err.message),
            })}
            isResuming={resumeMutation.isLoading}
          />
        )}
      </div>

      {/* Plan approval bar */}
      {mission.state === 'awaiting_approval' && (
        <div className="px-4 md:px-6 py-3 border-b border-primary/30 bg-primary/5">
          <div className="flex items-center justify-between gap-4">
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 text-sm text-primary">
                <Eye className="w-4 h-4 shrink-0" />
                <span>Review the plan below, then approve or reject</span>
              </div>
              {/* Parallel info + budget estimate */}
              <div className="flex items-center gap-3 mt-1.5 text-[11px] text-muted-foreground">
                {mission.complexity_tier && (
                  <span>Complexity: <span className="font-medium text-foreground">{mission.complexity_tier}</span></span>
                )}
                {mission.token_budget_estimate != null && mission.token_budget_estimate > 0 && (
                  <span>Est. tokens: <span className="font-medium text-foreground">{mission.token_budget_estimate.toLocaleString()}</span></span>
                )}
                {Array.isArray(mission.parallel_groups) && mission.parallel_groups.length > 0 && (
                  <span>Parallel groups: <span className="font-medium text-foreground">{mission.parallel_groups.join(', ')}</span></span>
                )}
                {mission.has_synthesis_tasks && (
                  <span className="text-agent">Has synthesis tasks</span>
                )}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {/* Max concurrent override */}
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-muted-foreground whitespace-nowrap">Parallel:</span>
                <Select
                  value={maxConcurrentOverride ?? String(mission.max_concurrent)}
                  onValueChange={(v) => setMaxConcurrentOverride(v)}
                >
                  <SelectTrigger aria-label="Max concurrent steps" className="h-7 w-16 text-xs !rounded-md">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="1">1</SelectItem>
                    <SelectItem value="2">2</SelectItem>
                    <SelectItem value="3">3</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              {/* Token budget override (F165) */}
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-muted-foreground whitespace-nowrap">Budget:</span>
                <Input
                  type="number"
                  inputMode="numeric"
                  min={BUDGET_MIN_TOKENS}
                  step={BUDGET_MIN_TOKENS}
                  placeholder={mission.token_budget_estimate != null ? String(mission.token_budget_estimate) : 'tokens'}
                  value={tokenBudgetOverride}
                  onChange={(e) => setTokenBudgetOverride(e.target.value)}
                  className="h-7 w-28 text-xs"
                  aria-label="Token budget for this mission"
                />
              </div>
              <Button
                variant="outline"
                size="sm"
                className="text-destructive border-destructive/30 hover:bg-destructive/10"
                onClick={() => setShowRejectInput((prev) => !prev)}
              >
                <XCircle className="w-3.5 h-3.5 mr-1.5" />
                Reject
              </Button>
              <Button
                size="sm"
                className="bg-success hover:bg-success/80 text-white"
                disabled={approveMutation.isLoading}
                onClick={() => {
                  const { body, error } = approveBody(maxConcurrentOverride, tokenBudgetOverride, mission.max_concurrent)
                  if (error) {
                    toast.error(error)
                    return
                  }
                  approveMutation.mutate(
                    { id: missionId, body },
                    {
                      onSuccess: () => {
                        toast.success('Plan approved — mission is running')
                        setMaxConcurrentOverride(null)
                        setTokenBudgetOverride('')
                      },
                      onError: (err) => toast.error(err.message),
                    },
                  )
                }}
              >
                <Check className="w-3.5 h-3.5 mr-1.5" />
                Approve
              </Button>
            </div>
          </div>

          {showRejectInput && (
            <div className="mt-3 flex gap-2">
              <Textarea
                placeholder="Why should this plan be revised?"
                value={rejectFeedback}
                onChange={(e) => setRejectFeedback(e.target.value)}
                className="min-h-[60px] text-sm bg-background/50"
                rows={2}
              />
              <Button
                variant="destructive"
                size="sm"
                className="self-end"
                disabled={rejectMutation.isLoading || !rejectFeedback.trim()}
                onClick={() =>
                  rejectMutation.mutate(
                    { id: missionId, body: { reason: rejectFeedback.trim() } },
                    {
                      onSuccess: () => {
                        toast.success('Plan rejected — provide more details')
                        setRejectFeedback('')
                        setShowRejectInput(false)
                      },
                      onError: (err) => toast.error(err.message),
                    },
                  )
                }
              >
                Send
              </Button>
            </div>
          )}
        </div>
      )}

      {/* Main content */}
      <div className="flex-1 min-h-0">
        <MissionWorkspacePanels
          missionId={missionId}
          mission={mission}
          isTerminal={isTerminal}
          isMobile={isMobile}
          selectedTaskId={selectedTaskId}
          selectedTask={selectedTask}
          rightTab={rightTab}
          onRightTabChange={setRightTab}
          onTaskSelect={handleTaskSelect}
          onCloseInspector={handleCloseInspector}
        />
      </div>
    </div>
  )
}
