/**
 * PRD-288 Wave 1 (US-106, US-105) — the install's modules, one module, and the three writes on them.
 * ===================================================================================================
 *
 * React Query over the apiClient module methods (§9.3), in the house style of
 * use-installed-themes.ts. The server enforces every rule (who manages, the fresh sign-in check,
 * present, allowed, the scopes shown); these hooks only call it and refresh what changed.
 *
 * - Query keys are scoped by workspace id, so switching workspaces clears the cache.
 * - Switching on goes through `useStepUp` (lib/theme-host/api.ts), as the theme writes do: SaaS
 *   shows Clerk's "confirm it's you" and sends the same scopes once more; the local edition calls
 *   straight through.
 * - Every write refreshes the modules and the menu (`['menu']`, the prefix the menu is fetched
 *   under), because switching a module on or off adds or removes its menu entry; and the agents,
 *   because switching a module off or on pauses or resumes its agents.
 * - Replacing a copy with its module's newer default (PRD-290 US-103) is one more write, refreshed the same way,
 *   and through `useStepUp` too.
 * - A refusal shows the server's sentence (`themeErrorMessage`). One that means the row on screen is
 *   out of date (404 gone; 409, which is every refusal of switching, among them the scopes shown no
 *   longer being the manifest's) also reloads the rows, so the next try starts from what the server
 *   holds. A 422 is only a malformed body: its text is not a sentence and nothing is reloaded.
 * - Adding a module's package (a system admin, PRD-288 D24) goes through `useStepUp` too. Its refusal is
 *   shown in the dialog, not as a toast: there a 422 is the package check's sentence, what to change.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { DEFAULT_REPLACED, MODULE_ADDED, PREVIOUS_KEY_REVOKED, SWITCHED_OFF } from '@/lib/modules/labels'
import type { ModulesCatalog } from '@/lib/modules/rows'
import type {
  ModuleInstallRequestResult,
  ModulePackageBody,
  ModulePackageResult,
  ModuleReplaceDefaultResult,
  ModuleRevokePreviousKeyResult,
  ModuleRotateKeyResult,
  ModuleRow,
  ModuleSwitchOffResult,
  ModuleSwitchOnResult,
} from '@/lib/modules/types'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'
import { AGENTS_KEY } from './agent-roster'
import { roomsQueryKeys } from './use-rooms'

export const moduleQueryKeys = {
  all: (workspaceId: string | null) => ['modules', workspaceId] as const,
  list: (workspaceId: string | null) => ['modules', workspaceId, 'list'] as const,
  catalog: (workspaceId: string | null) => ['modules', workspaceId, 'catalog'] as const,
  one: (workspaceId: string | null, moduleId: string) => ['modules', workspaceId, 'one', moduleId] as const,
}

/** The prefix the served menu is fetched under (PRD-288 §9.4): a module switched on or off changes it. */
export const MENU_QUERY_KEY = ['menu'] as const

const NOT_FOUND = 404
const CONFLICT = 409
/** Refusals that mean the row on screen is out of date: reload it, then show the server's words. */
const STALE_STATUSES: ReadonlySet<number> = new Set([NOT_FOUND, CONFLICT])
/** How many times a failed read of one module is tried again; never for a 404 (an unknown module). */
const MODULE_READ_RETRIES = 2

function useWorkspaceId(): string | null {
  return useWorkspace().workspace?.id ?? null
}

function statusOf(error: unknown): number | undefined {
  const status = (error as { status?: unknown } | null | undefined)?.status
  return typeof status === 'number' ? status : undefined
}

/** True for a 404: the install does not know this module. */
export function isUnknownModule(error: unknown): boolean {
  return statusOf(error) === NOT_FOUND
}

/** True when a write was refused because the row it acted on is out of date. */
export function isStaleModuleRefusal(error: unknown): boolean {
  const status = statusOf(error)
  return status !== undefined && STALE_STATUSES.has(status)
}

function useRefreshModules(): () => Promise<void> {
  const workspaceId = useWorkspaceId()
  const queryClient = useQueryClient()
  return async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: moduleQueryKeys.all(workspaceId) }),
      queryClient.invalidateQueries({ queryKey: MENU_QUERY_KEY }),
      queryClient.invalidateQueries({ queryKey: roomsQueryKeys.all }),
      queryClient.invalidateQueries({ queryKey: AGENTS_KEY }),
    ])
  }
}

// ============= QUERIES =============

/** Every module the install knows, with its states for this workspace (any member). */
export function useModules() {
  const workspaceId = useWorkspaceId()
  return useQuery<ModuleRow[]>({
    queryKey: moduleQueryKeys.list(workspaceId),
    enabled: !!workspaceId,
    queryFn: () => apiClient.getModules(),
    staleTime: 15_000,
  })
}

/** Workspace modules plus the configured per-agent module limit (PRD-297 US-101). */
export function useModulesCatalog() {
  const workspaceId = useWorkspaceId()
  return useQuery<ModulesCatalog>({
    queryKey: moduleQueryKeys.catalog(workspaceId),
    enabled: !!workspaceId,
    queryFn: () => apiClient.getModulesCatalog(),
    staleTime: 15_000,
  })
}

/** One module, for its plain page; a 404 (an unknown module) is not tried again. */
export function useModule(moduleId: string) {
  const workspaceId = useWorkspaceId()
  return useQuery<ModuleRow>({
    queryKey: moduleQueryKeys.one(workspaceId, moduleId),
    enabled: !!workspaceId && moduleId !== '',
    queryFn: () => apiClient.getModule(moduleId),
    retry: (failures, error) => !isUnknownModule(error) && failures < MODULE_READ_RETRIES,
    staleTime: 15_000,
  })
}

// ============= WRITES =============

/** One module write: the server's sentence on a refusal, a reload when the row was stale, a refresh on success. */
function useModuleWrite<Vars, Result>(run: (vars: Vars) => Promise<Result>, done: string | null) {
  const refresh = useRefreshModules()
  return useMutation<Result, unknown, Vars>({
    mutationFn: run,
    onSuccess: async () => {
      if (done) toast.success(done)
      await refresh()
    },
    onError: async (error) => {
      toast.error(themeErrorMessage(error))
      if (isStaleModuleRefusal(error)) await refresh()
    },
  })
}

export interface SwitchModuleOn {
  readonly moduleId: string
  /** Exactly the scopes the dialog showed. */
  readonly scopes: readonly string[]
}

/** Switch a module on with the scopes shown (manage + a fresh sign-in check); the key's secret comes once. */
export function useSwitchModuleOn() {
  const switchOn = useStepUp(apiClient.switchModuleOn.bind(apiClient))
  return useModuleWrite<SwitchModuleOn, ModuleSwitchOnResult>(
    ({ moduleId, scopes }) => switchOn(moduleId, scopes),
    null,
  )
}

/** Switch a module off and revoke its key; nothing else is deleted (manage). */
export function useSwitchModuleOff() {
  return useModuleWrite<string, ModuleSwitchOffResult>((moduleId) => apiClient.switchModuleOff(moduleId), SWITCHED_OFF)
}

/** Rotate an enabled module's service key without switching it off (manage + a fresh sign-in check). */
export function useRotateModuleKey() {
  const rotate = useStepUp((moduleId: string) => apiClient.rotateModuleKey(moduleId))
  return useModuleWrite<string, ModuleRotateKeyResult>((moduleId) => rotate(moduleId), null)
}

export interface RevokePreviousModuleKey {
  readonly moduleId: string
  /** The previous key id shown in the row, so a stale page refuses with 409 instead of revoking a newer key. */
  readonly previousKeyId: string
}

/** Revoke a module's previous overlap key while keeping its newest service key active (manage). */
export function useRevokePreviousModuleKey() {
  return useModuleWrite<RevokePreviousModuleKey, ModuleRevokePreviousKeyResult>(
    ({ moduleId, previousKeyId }) => apiClient.revokePreviousModuleKey(moduleId, previousKeyId),
    PREVIOUS_KEY_REVOKED,
  )
}

/** File one Task for the operator, or get back the one already open (manage). */
export function useRequestModuleInstall() {
  return useModuleWrite<string, ModuleInstallRequestResult>(
    (moduleId) => apiClient.requestModuleInstall(moduleId),
    null,
  )
}

export interface ReplaceModuleDefault {
  readonly moduleId: string
  readonly kind: 'agent' | 'playbook'
  /** The document's externalId. */
  readonly key: string
}

/**
 * Replace this workspace's copy of a module's agent or Playbook with its newer default (manage + a fresh sign-in
 * check, as switching on: it adds the newer document's apps, plugins and skills; PRD-290 US-103).
 */
export function useReplaceModuleDefault() {
  const replace = useStepUp(apiClient.replaceModuleDefault.bind(apiClient))
  return useModuleWrite<ReplaceModuleDefault, ModuleReplaceDefaultResult>(
    ({ moduleId, kind, key }) => replace(moduleId, kind, key),
    DEFAULT_REPLACED,
  )
}

export interface AddModulePackage {
  /** The manifest's own id (`module.id`): the server refuses a package sent to another module's path. */
  readonly moduleId: string
  readonly body: ModulePackageBody
}

/**
 * Add a module's package to the install, or replace the one there (a system admin + a fresh sign-in check).
 * On success the list reloads, so the module's row appears. A refusal is the caller's to show (the server's
 * sentence); a 409, another request adding the same module at the same moment, also reloads the rows.
 */
export function useAddModulePackage() {
  const put = useStepUp(apiClient.putModulePackage.bind(apiClient))
  const refresh = useRefreshModules()
  return useMutation<ModulePackageResult, unknown, AddModulePackage>({
    mutationFn: ({ moduleId, body }) => put(moduleId, body),
    onSuccess: async () => {
      toast.success(MODULE_ADDED)
      await refresh()
    },
    onError: async (error) => {
      if (isStaleModuleRefusal(error)) await refresh()
    },
  })
}
