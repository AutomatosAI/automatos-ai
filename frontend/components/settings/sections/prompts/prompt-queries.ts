'use client'

/**
 * PRD-294 §4.8 — the reads behind Settings → Prompts, through the typed client `@/lib/api/system-prompts`.
 * A read that fails is an error, never an empty list. The prompts are install-wide, so no key names a workspace.
 * After a change, `useRefreshPrompts` reads the list and the opened prompt again.
 */
import { useEffect, useRef } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import type { ApiHttpError } from '@/lib/api-client'
import {
  compareVersions, estimateTestRun, listCategories, listChanges, listPrompts, listTestCases, listTestRuns,
  listVersions,
  type PromptCategory, type PromptChange, type PromptComparison, type PromptTestCase, type PromptTestEstimate,
  type PromptTestRunSummary, type PromptVersion, type StoredPrompt,
} from '@/lib/api/system-prompts'

import { RUN_POLL_MS, isRunActive } from './prompt-model'

const ROOT = ['system-prompts'] as const

export interface PromptFilters {
  readonly category: string | null
  readonly search: string
}

export const NO_FILTERS: PromptFilters = { category: null, search: '' }

export const promptKeys = {
  list: (filters: PromptFilters) => [...ROOT, 'list', filters.category ?? '', filters.search] as const,
  categories: [...ROOT, 'categories'] as const,
  prompt: (promptId: string) => [...ROOT, 'prompt', promptId] as const,
  versions: (promptId: string) => [...ROOT, 'prompt', promptId, 'versions'] as const,
  changes: (promptId: string) => [...ROOT, 'prompt', promptId, 'changes'] as const,
  cases: (promptId: string) => [...ROOT, 'prompt', promptId, 'cases'] as const,
  runs: (promptId: string) => [...ROOT, 'prompt', promptId, 'runs'] as const,
  compare: (promptId: string, base: string, other: string) => [...ROOT, 'prompt', promptId, 'compare', base, other] as const,
  estimate: (promptId: string, versionId: string) => [...ROOT, 'prompt', promptId, 'estimate', versionId] as const,
}

function listOf<T>(answer: unknown, what: string): T[] {
  if (!Array.isArray(answer)) throw new Error(`Unexpected answer from ${what}`)
  return answer as T[]
}

export function usePromptList(filters: PromptFilters) {
  return useQuery<StoredPrompt[], ApiHttpError>({
    queryKey: promptKeys.list(filters),
    queryFn: async () => listOf<StoredPrompt>(await listPrompts(filters), 'the prompts'),
    keepPreviousData: true,
    retry: false,
  })
}

export function usePromptCategories() {
  return useQuery<PromptCategory[], ApiHttpError>({
    queryKey: promptKeys.categories,
    queryFn: async () => listOf<PromptCategory>(await listCategories(), 'the categories'),
    retry: false,
  })
}

/** Newest first, each with the latest test run on that exact version. Read only for a prompt that is shown. */
export function usePromptVersions(promptId: string, enabled = true) {
  return useQuery<PromptVersion[], ApiHttpError>({
    queryKey: promptKeys.versions(promptId),
    queryFn: async () => listOf<PromptVersion>(await listVersions(promptId), 'the versions'),
    enabled,
    retry: false,
  })
}

export function usePromptChanges(promptId: string) {
  return useQuery<PromptChange[], ApiHttpError>({
    queryKey: promptKeys.changes(promptId),
    queryFn: async () => listOf<PromptChange>(await listChanges(promptId), 'the record'),
    retry: false,
  })
}

export function usePromptCases(promptId: string) {
  return useQuery<PromptTestCase[], ApiHttpError>({
    queryKey: promptKeys.cases(promptId),
    queryFn: async () => listOf<PromptTestCase>(await listTestCases(promptId), 'the test cases'),
    retry: false,
  })
}

function runUnderWay(runs: readonly PromptTestRunSummary[] | undefined): PromptTestRunSummary | undefined {
  return runs?.find((run) => isRunActive(run.state))
}

/** `following`: read them again every `RUN_POLL_MS` while one is queued or running. */
export function usePromptRuns(promptId: string, following = false) {
  return useQuery<PromptTestRunSummary[], ApiHttpError>({
    queryKey: promptKeys.runs(promptId),
    queryFn: async () => listOf<PromptTestRunSummary>(await listTestRuns(promptId), 'the test runs'),
    retry: false,
    refetchInterval: (runs) => (following && runUnderWay(runs) ? RUN_POLL_MS : false),
  })
}

/**
 * The prompt's run that is queued or running now, or undefined. While `following`, the runs are read again until it
 * ends; then the versions are, so Make live sees the new result with nobody on the run's own view, which follows it
 * itself (`useTestRun`).
 */
export function useRunUnderWay(promptId: string, following: boolean): PromptTestRunSummary | undefined {
  const client = useQueryClient()
  const underWay = runUnderWay(usePromptRuns(promptId, following).data)
  const running = underWay !== undefined
  const wasRunning = useRef(false)
  useEffect(() => {
    if (wasRunning.current && !running) void client.invalidateQueries({ queryKey: promptKeys.versions(promptId) })
    wasRunning.current = running
  }, [client, promptId, running])
  return underWay
}

export function useComparison(promptId: string, base: string, other: string) {
  return useQuery<PromptComparison, ApiHttpError>({
    queryKey: promptKeys.compare(promptId, base, other),
    queryFn: () => compareVersions(promptId, base, other),
    enabled: Boolean(base && other),
    retry: false,
  })
}

/** What a run of the draft would take; read when the Test question opens, never cached past it. */
export function useEstimate(promptId: string, versionId: string, enabled: boolean) {
  return useQuery<PromptTestEstimate, ApiHttpError>({
    queryKey: promptKeys.estimate(promptId, versionId),
    queryFn: () => estimateTestRun(promptId, versionId),
    enabled,
    cacheTime: 0,
    retry: false,
  })
}

/** Reads the list and every read of the opened prompt again; resolves once they are back. */
export function useRefreshPrompts() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: ROOT })
}

/** Reads one prompt's versions and runs again: a run of it was started. */
export function useRefreshRuns(promptId: string) {
  const client = useQueryClient()
  return () => Promise.all([promptKeys.runs(promptId), promptKeys.versions(promptId)]
    .map((queryKey) => client.invalidateQueries({ queryKey })))
}

/** Reads one prompt's versions, record and runs again (a run ended). */
export function useRefreshPrompt(promptId: string) {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: promptKeys.prompt(promptId) })
}
