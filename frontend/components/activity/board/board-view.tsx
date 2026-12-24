'use client'

import { useState, useCallback, useMemo } from 'react'
import { DragDropContext, type DropResult } from '@hello-pangea/dnd'
import { Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { BoardColumn } from './board-column'
import { BoardFiltersBar } from './board-filters'
import { BoardTaskViewer } from './board-task-viewer'
import { useTicketMoves } from './cancel-ticket'
import { CreateTaskDialog } from './create-task-dialog'
import { useTicketDelete } from './delete-ticket'
import { HostOfflineBanner } from './host-offline-banner'
import { useMinute } from './use-minute'
import { useBoardEventStream } from '@/hooks/use-board-event-stream'
import { useBoardTasks, type BoardFilters } from '@/hooks/use-board-tasks'
import { useTicketDeepLink } from '@/hooks/use-ticket-deep-link'
import type { BoardTask, BoardStatus } from '@/types/board'
import { cn } from '@/lib/utils'
import { useCanAct } from '@/components/command-center/use-can-act'

interface BoardViewProps {
  period: string
  className?: string
}

export function BoardView({ period, className }: BoardViewProps) {
  const [filters, setFilters] = useState<BoardFilters>({ period })
  const [selectedAgentId, setSelectedAgentId] = useState<number | null>(null)
  const [openTask, setOpenTask] = useState<BoardTask | null>(null)
  const [focusQuestion, setFocusQuestion] = useState<number | null>(null)
  const [createOpen, setCreateOpen] = useState(false)

  // Merge agent filter from dropdown
  const activeFilters = { ...filters, agent_id: selectedAgentId }
  const { columns, isLoading, data } = useBoardTasks(activeFilters)
  // The board moves as its tickets do. Studio's shell opens the same stream for its own board (command-center-shell.tsx).
  useBoardEventStream(true)
  const minute = useMinute()
  const allTasks = useMemo(() => columns.flatMap((column) => column.tasks), [columns])
  // PRD-315 7.4: a card dropped on Cancelled asks first; every other drop moves at once.
  const { move, question } = useTicketMoves(allTasks)
  const { ask: askToDelete, question: deleteQuestion } = useTicketDelete(allTasks)
  // PRD-292 §4.10 (D11): a viewer reads the board; Create Task is not drawn and a card does not drag (board-card.tsx).
  const canAct = useCanAct()
  const activeAgents = useMemo(
    () => new Set(allTasks.flatMap((task) => (task.assignee ? [task.assignee.agent_id] : []))).size,
    [allTasks],
  )

  const totalTasks = data?.total ?? 0

  const handleDragEnd = (result: DropResult) => {
    if (!canAct || !result.destination) return
    const sourceStatus = result.source.droppableId as BoardStatus
    const destStatus = result.destination.droppableId as BoardStatus
    if (sourceStatus === destStatus) return

    move(result.draggableId, destStatus)
  }

  const [taskViewerOpen, setTaskViewerOpen] = useState(false)

  const handleOpenTask = useCallback((task: BoardTask, questionId: number | null = null) => {
    setOpenTask(task)
    setFocusQuestion(questionId)
    setTaskViewerOpen(true)
  }, [])

  // PRD-252 R1: ?task_id= (and &question=) open that ticket, fetched by id so a
  // period/agent filter that hides the card from the columns can't hide it from
  // the link. Closing the viewer drops the link.
  const clearDeepLink = useTicketDeepLink(handleOpenTask)

  const handleTaskViewerChange = useCallback((open: boolean) => {
    setTaskViewerOpen(open)
    if (!open) {
      setOpenTask(null)
      clearDeepLink()
    }
  }, [clearDeepLink])

  const handleSelectAgent = useCallback((agentId: number | null) => {
    setSelectedAgentId(agentId)
  }, [])

  return (
    <div className={cn('space-y-3', className)}>
      {/* PRD-235 W3: Claude Code agents need the paired host; say so once, at the top */}
      <HostOfflineBanner />
      {/* Filters + Create */}
      <div className="flex items-center gap-2">
        <BoardFiltersBar
          filters={filters}
          onFiltersChange={setFilters}
          selectedAgentId={selectedAgentId}
          onSelectAgent={handleSelectAgent}
          agentCount={activeAgents}
          taskCount={totalTasks}
          className="flex-1"
        />
        {canAct && (
          <Button size="sm" onClick={() => setCreateOpen(true)} className="shrink-0">
            <Plus className="w-3.5 h-3.5 mr-1.5" />
            Create Ticket
          </Button>
        )}
      </div>

      {canAct && <CreateTaskDialog open={createOpen} onOpenChange={setCreateOpen} />}

      {/* Board layout — full width, no sidebar */}
      <div className="flex gap-0 overflow-hidden rounded-xl border border-border/30">
        <DragDropContext onDragEnd={handleDragEnd}>
          <div className="flex-1 flex gap-1 overflow-x-auto p-2 min-h-[500px]">
            {isLoading ? (
              Array.from({ length: 5 }).map((_, i) => (
                <div key={i} className="flex-1 min-w-[240px] space-y-2 p-2">
                  <div className="h-6 w-24 bg-secondary/30 rounded animate-pulse" />
                  {Array.from({ length: 3 - i }).map((_, j) => (
                    <div key={j} className="h-32 bg-secondary/20 rounded-lg animate-pulse" />
                  ))}
                </div>
              ))
            ) : (
              columns.map((column) => (
                <BoardColumn
                  key={column.status}
                  column={column}
                  onOpenTask={handleOpenTask}
                  onDeleteTask={askToDelete}
                  minute={minute}
                />
              ))
            )}
          </div>
        </DragDropContext>
      </div>
      {question}
      {deleteQuestion}

      {/* Task viewer modal */}
      <BoardTaskViewer task={openTask} open={taskViewerOpen} focusQuestionId={focusQuestion} onOpenChange={handleTaskViewerChange} />
    </div>
  )
}
