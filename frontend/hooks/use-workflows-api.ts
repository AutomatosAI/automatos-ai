/** PRD-320: workflows and their runs, from the API. A run that is open is read again every few seconds. */

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'
import type {
  CardAnswer,
  CasePath,
  Draft,
  DraftRow,
  DrawnFile,
  Loaded,
  Repository,
  StandingRules,
  TurnOnOptions,
  WebhookDeliveriesResponse,
  WebhookReplayResponse,
  WebhookSecretResponse,
  WebhookTestResponse,
  Workflow,
  WorkflowRun,
  WorkflowRunRow,
  WorkflowsPage,
} from '@/types/workflows'
import { needsYouQueryKeys } from './use-needs-you'

const DEFINITIONS = '/api/workflow-definitions'
const RUNS = '/api/workflow-runs'
const DRAFTS = '/api/workflow-drafts'
const RULES = '/api/workflow-rules'
const REPOSITORY = '/api/workflow-repository'
const OPEN_RUN_MS = 5_000
const LIST_MS = 30_000

export const workflowKeys = {
  all: ['workflow-engine'] as const,
  list: (archived: boolean) => ['workflow-engine', 'list', archived] as const,
  one: (id: string, version?: number) => ['workflow-engine', 'one', id, version ?? null] as const,
  runs: (state: 'open' | 'ended', workflow?: string) => ['workflow-engine', 'runs', state, workflow ?? null] as const,
  run: (id: string) => ['workflow-engine', 'run', id] as const,
  drafts: ['workflow-engine', 'drafts'] as const,
  rules: ['workflow-engine', 'rules'] as const,
  repository: ['workflow-engine', 'repository'] as const,
  draft: (id: string) => ['workflow-engine', 'draft', id] as const,
  path: (source: string, given: Record<string, unknown>) => ['workflow-engine', 'path', source, given] as const,
  drawn: (source: string) => ['workflow-engine', 'drawn', source] as const,
  webhookDeliveries: (id: string, limit: number, outcome?: string) =>
    ['workflow-engine', 'webhook-deliveries', id, limit, outcome ?? null] as const,
}

const send = <T,>(path: string, body: unknown = {}) => apiClient.request<T>(path, { method: 'POST', body: JSON.stringify(body) })

export function useWorkflows(archived = false) {
  return useQuery<WorkflowsPage>({
    queryKey: workflowKeys.list(archived),
    queryFn: () => apiClient.request(`${DEFINITIONS}?archived=${archived}`),
    staleTime: 15_000,
    refetchInterval: LIST_MS,
  })
}

/** The second person's yes to a version that changes something outside. */
export const useLetRun = (id: string) => useChange((version: number) => send<Saved>(`${DEFINITIONS}/${id}/versions/${version}/let-run`))

export function useWorkflow(id: string, version?: number) {
  return useQuery<Workflow>({
    queryKey: workflowKeys.one(id, version),
    queryFn: () => apiClient.request(`${DEFINITIONS}/${id}${version ? `?version=${version}` : ''}`),
    keepPreviousData: true,
  })
}

/** Open runs come with the longest wait first, and ended ones with the latest first. */
export function useWorkflowRuns(state: 'open' | 'ended', workflow?: string, enabled = true) {
  return useQuery<{ runs: WorkflowRunRow[] }>({
    queryKey: workflowKeys.runs(state, workflow),
    queryFn: () => apiClient.request(`${RUNS}?state=${state}${workflow ? `&workflow=${workflow}` : ''}`),
    refetchInterval: LIST_MS,
    enabled,
  })
}

/** Also after the end, while the engine still finds out what became of a change that was sent. */
const isMoving = (run: WorkflowRun) => !run.ended_at || Object.values(run.steps).some((step) => step.state === 'working')

export function useWorkflowRun(id: string) {
  return useQuery<WorkflowRun>({
    queryKey: workflowKeys.run(id),
    queryFn: () => apiClient.request(`${RUNS}/${id}`),
    refetchInterval: (run) => (run && isMoving(run) ? OPEN_RUN_MS : false),
  })
}

/** The picture of a file that is not saved, or what is wrong with it. */
export function useDrawnFile(source: string) {
  return useQuery<DrawnFile>({
    queryKey: workflowKeys.drawn(source),
    queryFn: () => send(`${DEFINITIONS}/picture`, { source }),
    enabled: source.trim() !== '',
    keepPreviousData: true,
    staleTime: Infinity,
  })
}

/** Every change that waits to be saved, the latest first. */
export function useWorkflowDrafts() {
  return useQuery<{ drafts: DraftRow[] }>({ queryKey: workflowKeys.drafts, queryFn: () => apiClient.request(DRAFTS), refetchInterval: LIST_MS })
}

export function useWorkflowDraft(id: string) {
  return useQuery<Draft>({ queryKey: workflowKeys.draft(id), queryFn: () => apiClient.request(`${DRAFTS}/${id}`) })
}

/** Which steps run in a made-up case, and what the way depends on. Nothing is started. */
export function useCasePath(source: string, given: Record<string, unknown>, enabled: boolean) {
  return useQuery<CasePath>({
    queryKey: workflowKeys.path(source, given),
    queryFn: () => send(`${DEFINITIONS}/path`, { source, given }),
    enabled,
    keepPreviousData: true,
    staleTime: Infinity,
  })
}

function useChange<Given, Got>(change: (given: Given) => Promise<Got>, then?: (got: Got) => void) {
  const queries = useQueryClient()
  return useMutation<Got, Error, Given>({
    mutationFn: change,
    onSuccess: (got) => {
      void queries.invalidateQueries({ queryKey: workflowKeys.all })
      void queries.invalidateQueries({ queryKey: needsYouQueryKeys.all })
      then?.(got)
    },
  })
}

type Saved = { id: string; version: number }

export const useCreateWorkflow = () =>
  useChange((given: { source: string; note?: string }) => send<Saved>(DEFINITIONS, given))

export const useSaveVersion = (id: string) =>
  useChange((given: { source: string; based_on: number; note?: string }) => send<Saved>(`${DEFINITIONS}/${id}/versions`, given))

export const useSaveDraft = (id: string) => useChange((_: void) => send<Saved>(`${DRAFTS}/${id}/save`))

export const useThrowDraftAway = (id: string) => useChange((_: void) => send<DraftRow>(`${DRAFTS}/${id}/throw-away`))

export interface GivenEdits {
  workflow?: string
  based_on?: number
  draft?: string
  edits: Array<{ path: Array<string | number>; value: string | number | boolean }>
}

/** Change values on the picture. It makes a draft. */
export const useEditValues = () => useChange((given: GivenEdits) => send<Draft>(DRAFTS, given))

export const useArchiveWorkflow = (id: string) =>
  useChange((archived: boolean) => send<{ archived: boolean }>(`${DEFINITIONS}/${id}/${archived ? 'archive' : 'restore'}`))

/** From now on it starts by itself. The secret of a signed call comes back this once. */
export const useTurnOn = (id: string) =>
  useChange((options?: TurnOnOptions | void) =>
    send<{ id: string; address: string | null; secret: string | null }>(`${DEFINITIONS}/${id}/turn-on`, options ?? {})
  )

export const useTurnOff = (id: string) => useChange((_: void) => send<{ id: string }>(`${DEFINITIONS}/${id}/turn-off`))

/** Redacted webhook delivery receipts for a workflow trigger (PRD-324 US-203). */
export function useWebhookDeliveries(
  id: string,
  options: { limit?: number; outcome?: string; enabled?: boolean } = {},
) {
  const limit = options.limit ?? 50
  const outcome = options.outcome?.trim() || undefined
  const params = new URLSearchParams({ limit: String(limit) })
  if (outcome) params.set('outcome', outcome)
  return useQuery<WebhookDeliveriesResponse>({
    queryKey: workflowKeys.webhookDeliveries(id, limit, outcome),
    queryFn: () => apiClient.request(`${DEFINITIONS}/${id}/webhook/deliveries?${params.toString()}`),
    enabled: options.enabled ?? true,
  })
}

export function useSetWebhookSecret(id: string) {
  const submit = useStepUp((body: { secret: string; signature_profile?: string }) =>
    send<WebhookSecretResponse>(`${DEFINITIONS}/${id}/webhook/set-secret`, body)
  )
  return useChange(submit)
}

export function useRotateWebhookSecret(id: string) {
  const submit = useStepUp((body: { secret?: string; grace_minutes?: number }) =>
    send<WebhookSecretResponse>(`${DEFINITIONS}/${id}/webhook/rotate-secret`, body)
  )
  return useChange(submit)
}

export const useReplayWebhookDelivery = (id: string) =>
  useChange(({ deliveryId, override_fields }: { deliveryId: string; override_fields?: Record<string, unknown> }) =>
    send<WebhookReplayResponse>(
      `${DEFINITIONS}/${id}/webhook/deliveries/${encodeURIComponent(deliveryId)}/replay`,
      override_fields ? { override_fields } : {}
    )
  )

export const useTestWebhook = (id: string) =>
  useMutation<WebhookTestResponse, Error, { payload: Record<string, unknown>; headers?: Record<string, string> }>({
    mutationFn: (body) => send<WebhookTestResponse>(`${DEFINITIONS}/${id}/webhook/test`, body),
  })

export const useStartRun = (id: string) =>
  useChange((facts: Record<string, unknown>) => send<WorkflowRunRow>(`${DEFINITIONS}/${id}/runs`, { facts }))

/** Each answers with the run as it is now, so the page shows it at once. */
function useRunChange<Given>(id: string, change: (given: Given) => Promise<WorkflowRun>) {
  const queries = useQueryClient()
  return useChange(change, (run) => queries.setQueryData(workflowKeys.run(id), run))
}

export const useControlRun = (id: string) =>
  useRunChange(id, (how: 'pause' | 'resume' | 'stop') => send(`${RUNS}/${id}/${how}`))

export interface GivenAnswer {
  card: number
  answer: CardAnswer
  values?: Record<string, unknown>
  reason?: string
}

export const useAnswerCard = (id: string) =>
  useRunChange(id, ({ card, ...answer }: GivenAnswer) => send(`${RUNS}/${id}/cards/${card}/answer`, answer))

export const useTakeBack = (id: string) => useRunChange(id, (card: number) => send(`${RUNS}/${id}/cards/${card}/take-back`))

export const useNameStandIn = (id: string) =>
  useRunChange(id, ({ card, ...who }: { card: number; person: number; reason: string }) =>
    send(`${RUNS}/${id}/cards/${card}/stand-in`, who))

export function useWorkflowRepository() {
  return useQuery<{ repository: Repository | null; may: boolean }>({ queryKey: workflowKeys.repository, queryFn: () => apiClient.request(REPOSITORY) })
}

/** Where the files are kept: a repository, or null for here. */
export const useKeepWorkflowsIn = () =>
  useChange((where: Repository | null) => apiClient.request(REPOSITORY, where ? { method: 'PUT', body: JSON.stringify(where) } : { method: 'DELETE' }))

/** What loading the newest commit would do. It changes nothing here. */
export const useLookInRepository = () => useMutation<Loaded, Error, void>({ mutationFn: () => send<Loaded>(`${REPOSITORY}/look`) })

export const useLoadFromRepository = () => useChange((commit: string) => send<Loaded>(`${REPOSITORY}/load`, { commit }))

export function useStandingRules() {
  return useQuery<StandingRules>({ queryKey: workflowKeys.rules, queryFn: () => apiClient.request(RULES) })
}

export interface NewStandingRule {
  name: string
  check: string
  /** For each input that matters, the values that the rule covers. */
  only_for: Record<string, unknown[]>
  reason: string
  ends_at: string
}

export const useTurnRuleOn = () => useChange((given: NewStandingRule) => send<{ id: string }>(RULES, given))

export const useTurnRuleOff = () => useChange((id: string) => send<{ id: string }>(`${RULES}/${id}/turn-off`))
