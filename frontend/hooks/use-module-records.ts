/**
 * PRD-288 §11.3 — a module's records, read and written through apiClient by the viewer's own keys.
 *
 * React Query over the apiClient records methods, in the style of use-modules.ts: the keys are scoped by
 * workspace, and every write reloads everything under `moduleRecordKeys.all(ws, moduleId)` (the types and
 * their counts, every list, every record and every count), because one write can change any of them. The
 * server enforces every rule (who may read, change and run an action; the data's checks; the module's
 * state); these hooks only call it. Nothing is read from the browser's own storage.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import type { FieldValue, ModuleRecord, RecordsAnswer, RecordsPage, RecordsQuery, Where } from '@/lib/described-pages/types'

function recordsRoot(ws: string | undefined, moduleId: string) {
  return ['modules', ws, 'records', moduleId] as const
}

export const moduleRecordKeys = {
  all: recordsRoot,
  types: (ws: string | undefined, moduleId: string) => [...recordsRoot(ws, moduleId), 'types'] as const,
  list: (ws: string | undefined, moduleId: string, type: string, query: RecordsQuery) =>
    [...recordsRoot(ws, moduleId), 'list', type, query] as const,
  one: (ws: string | undefined, moduleId: string, type: string, recordId: string) =>
    [...recordsRoot(ws, moduleId), 'one', type, recordId] as const,
  count: (ws: string | undefined, moduleId: string, type: string, where: Where | undefined) =>
    [...recordsRoot(ws, moduleId), 'count', type, where ?? null] as const,
}

const RECORDS_STALE_MS = 15_000

function useWorkspaceId(): string | undefined {
  return useWorkspace().workspace?.id
}

/** The module's types and actions, as this caller may use them (`GET /records`). */
export function useModuleRecordTypes(moduleId: string) {
  const ws = useWorkspaceId()
  return useQuery<RecordsAnswer>({
    queryKey: moduleRecordKeys.types(ws, moduleId),
    enabled: !!ws && moduleId !== '',
    queryFn: () => apiClient.getModuleRecordTypes(moduleId),
    staleTime: RECORDS_STALE_MS,
  })
}

/** One page of a type's records; the page on screen stays while the next one loads. */
export function useModuleRecordList(moduleId: string, type: string, query: RecordsQuery, enabled = true) {
  const ws = useWorkspaceId()
  return useQuery<RecordsPage>({
    queryKey: moduleRecordKeys.list(ws, moduleId, type, query),
    enabled: enabled && !!ws,
    queryFn: () => apiClient.listModuleRecords(moduleId, type, query),
    keepPreviousData: true,
    staleTime: RECORDS_STALE_MS,
  })
}

/** How many of a type's records match `where`. */
export function useModuleRecordCount(moduleId: string, type: string, where: Where | undefined, enabled = true) {
  const ws = useWorkspaceId()
  return useQuery<number>({
    queryKey: moduleRecordKeys.count(ws, moduleId, type, where),
    enabled: enabled && !!ws,
    queryFn: () => apiClient.countModuleRecords(moduleId, type, where),
    staleTime: RECORDS_STALE_MS,
  })
}

/** One record; nothing is asked while `recordId` is null. */
export function useModuleRecord(
  moduleId: string,
  type: string,
  recordId: string | null,
  options?: { readonly staleTime?: number },
) {
  const ws = useWorkspaceId()
  return useQuery<ModuleRecord>({
    queryKey: moduleRecordKeys.one(ws, moduleId, type, recordId ?? ''),
    enabled: !!ws && recordId !== null,
    queryFn: () => apiClient.getModuleRecord(moduleId, type, recordId as string),
    staleTime: options?.staleTime ?? RECORDS_STALE_MS,
  })
}

/** Reloads every records query of the module: what a write may have changed. */
export function useRefreshModuleRecords(moduleId: string): () => Promise<void> {
  const ws = useWorkspaceId()
  const queryClient = useQueryClient()
  return () => queryClient.invalidateQueries({ queryKey: moduleRecordKeys.all(ws, moduleId) })
}

export interface SaveModuleRecord {
  readonly type: string
  /** Null makes a record; an id changes that record with `data` (only the fields that changed). */
  readonly recordId: string | null
  readonly data: Record<string, FieldValue>
}

/** Makes or changes a record, then reloads the module's records. A refusal reaches the caller as thrown. */
export function useSaveModuleRecord(moduleId: string) {
  const refresh = useRefreshModuleRecords(moduleId)
  return useMutation<ModuleRecord, unknown, SaveModuleRecord>({
    mutationFn: ({ type, recordId, data }) =>
      recordId === null
        ? apiClient.createModuleRecord(moduleId, type, data)
        : apiClient.changeModuleRecord(moduleId, type, recordId, data),
    onSuccess: refresh,
  })
}

export interface RunModuleRecordAction {
  readonly type: string
  readonly recordId: string
  readonly action: string
}

/** Runs a declared action on one record, then reloads the module's records. */
export function useRunModuleRecordAction(moduleId: string) {
  const ws = useWorkspaceId()
  const queryClient = useQueryClient()
  const refresh = useRefreshModuleRecords(moduleId)
  return useMutation<ModuleRecord, unknown, RunModuleRecordAction>({
    mutationFn: ({ type, recordId, action }) => apiClient.runModuleRecordAction(moduleId, type, recordId, action),
    onSuccess: (updated, { type, recordId }) => {
      queryClient.setQueryData(moduleRecordKeys.one(ws, moduleId, type, recordId), updated)
      return refresh()
    },
  })
}
