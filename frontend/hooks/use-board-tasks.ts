/**
 * Board task management hooks (PRD-72 v2).
 * Fetches tasks from /api/v1/tasks, groups by board status,
 * with optimistic drag-and-drop updates.
 */

import { useCallback, useMemo, useRef } from 'react'
import { replaceEqualDeep, useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { cardResultOf } from '@/hooks/card-result'
import { useAssignableAgents } from '@/hooks/use-agent-api'
import { apiClient } from '@/lib/api-client'
import type { BoardTask, BoardStatus, BoardColumn } from '@/types/board'
import { BOARD_COLUMNS } from '@/types/board'
import { ticketNumber } from '@/lib/ticket-number'
import { rowStatusOf } from '@/lib/proactive/row-status'
import { pullRequestOf, type ApprovalPullRequest } from '@/lib/ticket-pull-request'

// ============= TYPES =============

export interface BoardFilters {
  agent_id?: number | null
  priority?: string | null
  type?: string | null
  search?: string | null
  period?: string
  /** PRD-268 US-W01a: only the tickets a suggestion's Start filed (source_type 'suggestion'). */
  from_suggestions?: boolean
}

/** What filed a ticket from a suggestion's Start (orchestrator services/proactive/start_ticket.py SOURCE_SUGGESTION). */
export const SUGGESTION_SOURCE = 'suggestion'

/** The board's client-side filters: the type (mission, playbook, task) and "From suggestions". */
export function keptByFilters(task: BoardTask, filters?: BoardFilters): boolean {
  if (filters?.type && task.type !== filters.type) return false
  return !filters?.from_suggestions || task.source_type === SUGGESTION_SOURCE
}

interface BoardResponse {
  readonly tasks: BoardTask[]
  readonly total: number
  /** The workspace the tickets were read for, so another workspace's never stand in while a new list loads. Unset on a
   * list read before the workspace was known. */
  readonly workspaceId?: string
}

/** What POST /api/v1/tasks/{id}/approve returns; `action_result` is null without an approval_action. */
export interface ApproveResult {
  task_id?: number | string
  status?: string
  action_result?: { type?: string; title?: string; topic?: string; warning?: string } | null
}

// ============= QUERY KEYS =============

export const boardQueryKeys = {
  all: ['board'] as const,
  /** Every list of tickets, and none of the single tickets. */
  lists: ['board', 'tasks'] as const,
  tasks: (filters?: any) => ['board', 'tasks', filters] as const,
  task: (taskId: string) => ['board', 'task', taskId] as const,
  /** The ticket open in the viewer. */
  opened: (taskId: string) => ['board', 'opened', taskId] as const,
}

// ============= HOOKS =============

/** One ticket in full (GET /api/v1/tasks/{id}): the board's list leaves its result out. */
export async function fetchBoardTask(taskId: string): Promise<BoardTask> {
  return mapTaskToBoardTask(await apiClient.request<any>(`/api/v1/tasks/${taskId}`))
}

/**
 * One board task by id (GET /api/v1/tasks/{id}) — for deep links such as the
 * calendar's "Open on board" (?task_id=), which must open the card even when
 * the loaded columns are filtered and don't contain it. Disabled without an id.
 */
export function useBoardTask(taskId: string | null) {
  return useQuery<BoardTask>({
    queryKey: boardQueryKeys.task(taskId ?? ''),
    queryFn: () => fetchBoardTask(taskId ?? ''),
    enabled: Boolean(taskId),
    staleTime: 30000,
  })
}

const NO_TICKETS: BoardTask[] = []

/** The filters the server applies; the others (type, "From suggestions") are applied here, so changing one asks nothing. */
function askedFilters(filters?: BoardFilters) {
  return {
    agent_id: filters?.agent_id || null,
    priority: filters?.priority || null,
    search: filters?.search || null,
  }
}

function boardEndpoint({ agent_id, priority, search }: ReturnType<typeof askedFilters>): string {
  const params = new URLSearchParams()
  if (agent_id) params.set('agent_id', String(agent_id))
  if (priority) params.set('priority', priority)
  if (search) params.set('search', search)
  // F225: every open ticket, whatever its age (an old one in Review fell off the
  // newest 200); only Done and Cancelled are windowed, to the newest 200.
  params.set('finished_limit', '200')
  // The light answer: what a card shows, without results and prompts. A server that does not know it answers in full.
  params.set('view', 'card')
  return `/api/v1/tasks?${params.toString()}`
}

/** Each parent ticket with how many children it has; a ticket without any stays the same object. */
function withChildCounts(tasks: BoardTask[]): BoardTask[] {
  const counts = new Map<string, number>()
  for (const { parent_task_id } of tasks) {
    if (parent_task_id) counts.set(parent_task_id, (counts.get(parent_task_id) ?? 0) + 1)
  }
  return tasks.map((t) => (counts.has(t.id) ? { ...t, child_count: counts.get(t.id) } : t))
}

/**
 * Keeps the object of each ticket that did not change, matched by id, so only the changed cards are drawn again.
 * (The library's own sharing matches by position: one new ticket at the top would make every ticket look new.)
 */
export function shareUnchangedTickets(old: BoardResponse | undefined, next: BoardResponse): BoardResponse {
  if (!old) return next
  const before = new Map(old.tasks.map((t) => [t.id, t]))
  const tasks = next.tasks.map((t) => replaceEqualDeep(before.get(t.id), t))
  const unchanged = tasks.length === old.tasks.length && tasks.every((t, at) => t === old.tasks[at])
  return { ...next, tasks: unchanged ? old.tasks : tasks }
}

/** Whether a ticket of this status sits in the column: some columns hold more than their own status. */
function sitsIn(column: BoardStatus, status: string): boolean {
  if (column === 'done') return status === 'done' || status === 'completed'
  if (column === 'in_progress') return status === 'in_progress' || status === 'running'
  if (column === 'cancelled') return status === 'cancelled' || status === 'closed'   // PRD-252 R7: one stage
  return status === column
}

/** The columns, with the client-side filters. A child ticket nests under its parent's card. */
function groupIntoColumns(tasks: BoardTask[], filters: BoardFilters): BoardColumn[] {
  const shown = tasks.filter((t) => !t.parent_task_id && keptByFilters(t, filters))
  return BOARD_COLUMNS.map((column) => {
    const inColumn = shown.filter((t) => sitsIn(column.status, t.status))
    return { ...column, count: inColumn.length, tasks: inColumn }
  })
}

/**
 * Puts each ticket's agent's icon on it. The API sends none: the web works an icon out from the agent's category, on
 * the list of agents the board reads for its pickers. A ticket whose agent has no icon stays the same object.
 */
export function useTicketIcons(): (ticket: BoardTask) => BoardTask {
  const { data: agents } = useAssignableAgents()
  const icons = useMemo(
    () => new Map((agents ?? []).filter((agent) => agent.premium_icon).map((agent): [number, string] => [agent.id, agent.premium_icon])),
    [agents],
  )
  return useCallback((ticket) => {
    const icon = ticket.assignee && icons.get(ticket.assignee.agent_id)
    return ticket.assignee && icon ? { ...ticket, assignee: { ...ticket.assignee, agent_icon: icon } } : ticket
  }, [icons])
}

/**
 * Fetch all board tasks from /api/v1/tasks and group into columns. While a changed search or filter loads, the board
 * keeps the tickets it shows; the columns stay the same objects until the tickets or the filters change.
 */
export function useBoardTasks(filters?: BoardFilters) {
  const workspaceId = useWorkspaceOptional()?.workspace?.id
  // The first workspace known here: a list read before any was known is that one's, and no later one's.
  const firstWorkspaceId = useRef(workspaceId)
  firstWorkspaceId.current ??= workspaceId
  const asked = askedFilters(filters)
  const type = filters?.type
  const fromSuggestions = filters?.from_suggestions
  const withIcon = useTicketIcons()

  const query = useQuery<BoardResponse>({
    queryKey: boardQueryKeys.tasks(asked),
    queryFn: async () => {
      const response = await apiClient.request<any>(boardEndpoint(asked))
      const tasks = withChildCounts((response.tasks ?? []).map((t: any) => mapTaskToBoardTask(t)))
      return { tasks, total: response.total ?? tasks.length, workspaceId }
    },
    // PRD-180 S1 (F090): no interval poll — the board LISTEN/NOTIFY SSE
    // (useBoardEventStream) invalidates this query on real pushed events, so
    // the board refetches the moment state changes, not on a 60s tick.
    staleTime: 30000,
    keepPreviousData: true,
    select: useCallback((answer: BoardResponse) => ({ ...answer, tasks: answer.tasks.map(withIcon) }), [withIcon]),
    structuralSharing: (old, next) => shareUnchangedTickets(old, next),
  })

  const readFor = query.data?.workspaceId ?? firstWorkspaceId.current
  const isOthers = query.isPreviousData && readFor !== workspaceId
  const data = isOthers ? undefined : query.data
  const tasks = data?.tasks ?? NO_TICKETS
  const columns = useMemo(
    () => groupIntoColumns(tasks, { type, from_suggestions: fromSuggestions }),
    [tasks, type, fromSuggestions],
  )

  return { data, columns, isLoading: query.isLoading || isOthers }
}

/**
 * Optimistic status update for drag-and-drop.
 */
export function useUpdateTaskStatus() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId, status }: { taskId: string; status: BoardStatus }) => {
      return apiClient.request(`/api/v1/tasks/${taskId}/status`, {
        method: 'PATCH',
        body: JSON.stringify({ status }),
      })
    },
    onMutate: async ({ taskId, status }) => {
      // The lists only: a single ticket's entry holds one ticket and has no list to move it in.
      await queryClient.cancelQueries({ queryKey: boardQueryKeys.lists })
      const previous = queryClient.getQueriesData({ queryKey: boardQueryKeys.lists })

      queryClient.setQueriesData<BoardResponse>(
        { queryKey: boardQueryKeys.lists },
        (old) => {
          if (!old) return old
          return {
            ...old,
            tasks: old.tasks.map((t) =>
              t.id === taskId ? { ...t, status } : t
            ),
          }
        }
      )

      return { previous }
    },
    onError: (err, _vars, context) => {
      if (context?.previous) {
        for (const [key, data] of context.previous) {
          queryClient.setQueryData(key, data)
        }
      }
      // #1094: a refused move says why ("Assign an agent first…"), not just snaps back.
      toast.error(err instanceof Error ? err.message : 'Could not change the status')
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

/**
 * What an Approve sends: the owner's note when there is one, and (Ticket PR fields) the pull request
 * the page showed, so the server merges nothing that changed since. Both optional: an older client,
 * or the phone, sends neither.
 */
export function approveBody(note?: string, pullRequest?: ApprovalPullRequest | null): Record<string, unknown> {
  return { ...(note ? { note } : {}), ...(pullRequest ? { pull_request: pullRequest } : {}) }
}

/**
 * Approve a task in review status — executes approval_action (e.g., publish blog).
 * PRD-252 R2: an optional note, kept on the ticket (F038: it was thrown away).
 */
export function useApproveTask() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId, note, pullRequest }: { taskId: string; note?: string; pullRequest?: ApprovalPullRequest | null }) => {
      return apiClient.request<ApproveResult>(`/api/v1/tasks/${taskId}/approve`, {
        method: 'POST',
        body: JSON.stringify(approveBody(note, pullRequest)),
      })
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

/** Ticket PR fields: the owner takes a wrong pull request off a ticket (a person only; the server checks). */
export function useRemovePullRequest() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId }: { taskId: string }) =>
      apiClient.request(`/api/v1/tasks/${taskId}/pull-request`, { method: 'DELETE' }),
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

/**
 * Reject a task in review status. PRD-252 R2: the owner's words are required
 * here; they lead the redo's brief (services/ticket_redo.py).
 */
export function useRejectTask() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId, feedback }: { taskId: string; feedback: string }) => {
      return apiClient.request(`/api/v1/tasks/${taskId}/reject`, {
        method: 'POST',
        body: JSON.stringify({ feedback }),
      })
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

/**
 * PRD-252 R2: Discuss's "Update ticket and re-queue" — the brief agreed in the
 * chat becomes the ticket's brief, and the ticket goes back to its agent.
 */
export function useRebriefTask() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId, brief }: { taskId: string; brief: string }) => {
      return apiClient.request<{ task_id: number; status: string }>(`/api/v1/tasks/${taskId}/rebrief`, {
        method: 'POST',
        body: JSON.stringify({ brief }),
      })
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

/**
 * PRD-161 S5: Run a task now — re-dispatch it immediately through the board loop.
 */
export function useRunTask() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ taskId }: { taskId: string }) => {
      return apiClient.request(`/api/v1/tasks/${taskId}/run-now`, {
        method: 'POST',
        body: JSON.stringify({}),
      })
    },
    // PRD-234: a refused Run Now (409 "Task is already running", 422 "Assign an
    // agent…") must never look like nothing happened.
    onError: (err) => {
      toast.error(err instanceof Error ? err.message : 'Run Now was refused')
    },
    onSettled: () => {
      queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    },
  })
}

// ============= HELPERS =============

/**
 * Map a /api/v1/tasks response item into a BoardTask.
 */
function mapTaskToBoardTask(item: any): BoardTask {
  const tags: string[] = item.tags ?? []
  const missionTag = tags.find((t: string) => t.startsWith('mission:'))
  const missionName = missionTag ? missionTag.slice(8) : undefined

  return {
    id: String(item.id),
    type: boardType(item),
    name: item.title ?? 'Untitled',
    description: item.description ?? undefined,
    status: (item.status as BoardStatus) ?? 'inbox',
    priority: item.priority ?? 'medium',
    tags: tags.filter((t: string) => !t.startsWith('mission:')),
    mission_name: missionName,
    mission_id: item.orchestration_run_id ? String(item.orchestration_run_id) : undefined,
    assignee: assigneeOf(item.agent),
    review_mode: item.review_mode ?? 'auto',
    created_at: item.created_at ?? undefined,
    started_at: item.started_at ?? undefined,
    completed_at: item.completed_at ?? undefined,
    error_message: item.error_message ?? undefined,
    attempts: item.attempts ?? 0,
    source_id: item.source_id ?? String(item.id),
    project_id: item.orchestration_run_id
      ? item.orchestration_run_id.slice(0, 8)
      : undefined,
    step_progress: item.planning_data?.step_progress ?? undefined,
    planning_data: planningDataOf(item.planning_data),
    parent_task_id: item.parent_task_id ? String(item.parent_task_id) : undefined,
    sla_deadline: item.sla_deadline ?? undefined,
    blocked_at: item.blocked_at ?? undefined,
    blocked_reason: item.blocked_reason ?? undefined,
    ...cardResultOf(item),
    runtime_ref: item.runtime_ref ?? undefined,  // PRD-234
    review_reason: item.review_reason ?? null,  // PRD-252 R3
    blocked_code: item.blocked_code ?? null,
    source_type: item.source_type ?? undefined,
    number: ticketNumber(item),  // PRD-252 R4; P256-FIX-N13-7: its workspace_seq when the API sent no number
    times_sent_back: item.times_sent_back ?? 0,  // PRD-252 D3
    kept_draft: item.kept_draft ?? null,  // F243: a failed redo keeps the draft it corrected
    knowledge_document_id: item.knowledge_document_id ?? null,  // PRE-11: its answer is in Knowledge
    pull_request: pullRequestOf(item.pull_request),  // Ticket PR fields: the pull request its session opened
    linked_room: item.linked_room ?? null,  // PRD-297 Wave 5 (US-501): the room opened from this ticket
    ...rowStatusOf(item),  // PRD-268 US-W04: display_state, next_step and retry, each checked
  }
}

/** The board's type from what filed the ticket: a playbook's run, a mission's card or step, else a task. */
function boardType(item: any): BoardTask['type'] {
  if (item.source_type === 'recipe' || item.source_type === 'playbook') return 'playbook'
  if (item.source_type === 'orchestration' || item.source_type === 'orchestration_task') return 'mission'
  return (item.type ?? 'task') as 'task'
}

function assigneeOf(agent: any): BoardTask['assignee'] {
  return agent ? { agent_id: agent.id, agent_name: agent.name } : undefined
}

function planningDataOf(data: any): BoardTask['planning_data'] {
  if (!data) return undefined
  return {
    // Normalize recipe_id (legacy) to playbook_id
    playbook_id: data.playbook_id ?? data.recipe_id,
    execution_id: data.execution_id,
    step_progress: data.step_progress,
    approval_action: data.approval_action,
  }
}
