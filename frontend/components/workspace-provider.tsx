'use client'

import { createContext, useContext, useState, useEffect, useRef, ReactNode } from 'react'
import { useQueryClient, type QueryClient } from '@tanstack/react-query'
import { useAuth, useOrganization } from '@/lib/auth-hooks'
import { usePathname } from 'next/navigation'
import { apiBaseUrl } from '@/lib/api-base-url'
import type { WorkspaceSocialsState, WorkspaceVoiceLiveState } from '@/lib/api-client'
import { withSession } from '@/lib/enterprise/session-transport'
import { resetNonQueryWorkspaceStores } from '@/lib/auth/client-session-cleanup'
import { sameWorkspaceRead, useQuietWorkspaceRead } from './use-quiet-workspace-read'

export { resetNonQueryWorkspaceStores }

const ACCEPT_INVITATION_ROUTE = /^\/accept-invitation(\/|$|\?)/

function queryKeyMentionsWorkspace(key: readonly unknown[], wsId: string): boolean {
    for (const part of key) {
        if (part === wsId) return true
        if (typeof part === 'string' && part.includes(wsId)) return true
        if (Array.isArray(part) && queryKeyMentionsWorkspace(part, wsId)) return true
        if (part && typeof part === 'object') {
            if (Object.values(part as Record<string, unknown>).some((v) => v === wsId || (typeof v === 'string' && v.includes(wsId)))) {
                return true
            }
        }
    }
    return false
}

/**
 * PRD-37: Workspace Context
 * Provides workspace information throughout the app
 */

/**
 * PRD-222 W1S2: server-side Auto-led onboarding state, surfaced on
 * `GET /api/workspaces/current`. The stage machine lives in the
 * `workspaces.onboarding` JSONB; the frontend reads this snapshot (never
 * localStorage — D8). Consumed by the onboarding surfaces (US-012..US-015).
 * Since PRD-265 the trial is credits in the credit ledger, not part of this
 * snapshot: the balance comes from `GET /api/v1/billing/summary`
 * (hooks/use-billing-summary.ts).
 */
export type OnboardingStage =
    | 'not_started'
    | 'questions'
    | 'teach'
    | 'proposal'
    | 'building'
    | 'boom'
    | 'powerup'
    | 'completed'
    | 'skipped'

export interface WorkspaceOnboarding {
    stage: OnboardingStage
}

/**
 * PRD-222 W2·S1b (US-024): the exposure profile, derived server-side from the
 * workspace's plan tier (PLAN_TIERS) and returned on GET /api/workspaces/current.
 * Drives progressive disclosure — which nav items show, which capability
 * families are on, and the marketplace depth. Hidden ≠ deleted (D5): the client
 * trims presentation only; routes and data are untouched.
 */
export interface WorkspaceExposure {
    plan: string
    display_name?: string | null
    display_price_usd?: number | null
    price_label?: string | null
    families: Record<string, boolean>
    marketplace_depth: number
    /** Visibility per gated nav key (e.g. { analytics: false, team: false }). */
    nav: Record<string, boolean>
}

export interface Workspace {
    id: string
    name: string
    slug: string
    plan: 'basic' | 'pro' | 'business' | 'enterprise'
    role: 'owner' | 'admin' | 'editor' | 'viewer' | 'member'
    planLimits: {
        max_agents: number
        max_workflows: number
        max_documents: number
        max_members: number
    }
    exposure?: WorkspaceExposure
    onboarding?: WorkspaceOnboarding
    /** PRD-251 D1: `available` is the platform master switch, `enabled` this workspace's. */
    socials?: WorkspaceSocialsState
    /** `available` is the SaaS plan gate for Auto Live, `enabled` this workspace's own switch. */
    voiceLive?: WorkspaceVoiceLiveState
    /** PRD-289: the install has rooms switched on (ROOMS_ENABLED); false until the server says so. */
    rooms?: boolean
    /** PRD-300: the install has dashboards switched on (DASHBOARDS_ENABLED); false until the server says so. */
    dashboards?: boolean
    webhookUrl?: string
    webhookKey?: string
    settings?: {
        integrations?: Record<string, string>
        [key: string]: unknown
    }
}

interface WorkspaceContextType {
    workspace: Workspace | null
    isLoading: boolean
    error: Error | null
    refreshWorkspace: () => Promise<void>
    /** PRD-319 US-108: the same workspace read again, with no "loading" and no error (use-quiet-workspace-read.ts). */
    quietRefreshWorkspace?: () => Promise<void>
    /** PRD-304 Wave 1: switch active workspace, persist to localStorage, and reset stale caches. */
    switchWorkspace?: (workspaceId: string) => Promise<boolean>
    /**
     * PRD-195 (G5): false when the caller's workspace role is 'viewer' —
     * write affordances (create/edit/delete buttons) should render disabled
     * instead of letting the click 403 against the backend gates.
     * `/api/workspaces/current` now returns the REAL per-tenant role.
     */
    canEdit: boolean
}

const WorkspaceContext = createContext<WorkspaceContextType | null>(null)

export function useWorkspace() {
    const context = useContext(WorkspaceContext)
    if (!context) {
        throw new Error('useWorkspace must be used within a WorkspaceProvider')
    }
    return context
}

/**
 * Non-throwing variant for components that may legitimately render outside the
 * provider (e.g. the studio shell rendered in isolation, or a preview surface).
 * Returns null when no provider is present so callers fail open rather than
 * crash. Prefer `useWorkspace()` inside the app shell where the provider is
 * guaranteed.
 */
export function useWorkspaceOptional() {
    return useContext(WorkspaceContext)
}

/** A pending invitation (409) sends the browser to accept it; true when it did. */
async function followPendingInvitation(response: Response): Promise<boolean> {
    if (response.status !== 409) return false
    const body = await response.json().catch(() => ({}))
    const detail = body?.detail || body
    if (detail?.code !== 'pending_invitation') return false
    const tokenFromServer = detail?.token as string | undefined
    const tokenFromUrl =
        typeof window !== 'undefined'
            ? new URL(window.location.href).searchParams.get('token')
            : null
    const token = tokenFromServer || tokenFromUrl
    const target = token
        ? `/accept-invitation?token=${encodeURIComponent(token)}`
        : '/accept-invitation'
    if (typeof window !== 'undefined') {
        window.location.href = target
    }
    return true
}

/** The workspace /api/workspaces/current answers with. */
function workspaceFrom(data: any): Workspace {
    return {
        id: data.id,
        name: data.name,
        slug: data.slug,
        plan: data.plan,
        role: data.role,
        planLimits: data.plan_limits,
        exposure: data.exposure ?? undefined,
        onboarding: data.onboarding ?? undefined,
        socials: data.socials ?? undefined,
        voiceLive: data.voice_live ?? undefined,
        rooms: data.rooms === true,
        dashboards: data.dashboards === true,
        webhookUrl: data.webhook_url,
        webhookKey: data.webhook_key,
        settings: data.settings || {},
    }
}

function readStoredWorkspaceId(): string | null {
    if (typeof window === 'undefined') return null
    try {
        return localStorage.getItem('last_active_workspace')
    } catch {
        return null
    }
}

function clearStoredWorkspaceId(): void {
    if (typeof window === 'undefined') return
    try {
        localStorage.removeItem('last_active_workspace')
    } catch {
        // Ignore blocked storage environments.
    }
}

/** F226: every request names the stored workspace. Reads sent before /current
 * answered used the old one, so when it changes they all refetch: a board and a
 * count from two workspaces never share a page. */
function rememberWorkspace(
    id: string,
    queryClient: QueryClient,
    previousId?: string | null,
    options?: { skipInvalidate?: boolean },
): void {
    if (typeof window === 'undefined') return
    const before = previousId !== undefined ? previousId : readStoredWorkspaceId()
    try {
        localStorage.setItem('last_active_workspace', id)
    } catch {
        // Ignore blocked storage environments.
    }
    if (!options?.skipInvalidate && before && before !== id) void queryClient.invalidateQueries()
}

async function isWorkspaceDisabledResponse(response: Response): Promise<boolean> {
    if (response.status !== 403) return false
    const errBody = await (typeof response.clone === 'function' ? response.clone() : response)
        .json()
        .catch(() => null)
    const detail = typeof errBody?.detail === 'string' ? errBody.detail.toLowerCase() : ''
    return detail.includes('workspace is disabled')
}

/** Every page waits for this read. The AI providers are its slowest field and nothing here uses them, so it asks for
 *  the answer without them; a server that does not know the parameter ignores it. */
const CURRENT_WORKSPACE_PATH = '/api/workspaces/current?ai_providers=false'

async function fetchCurrentWorkspaceResponse(
    token: string | null,
    previousId: string | null,
    allowFallback = true,
): Promise<Response> {
    const endpoint = `${apiBaseUrl().replace(/\/$/, '')}${CURRENT_WORKSPACE_PATH}`
    const requestInit = (workspaceId: string | null) =>
        withSession({
            headers: {
                ...(token ? { Authorization: `Bearer ${token}` } : {}),
                ...(workspaceId ? { 'X-Workspace-ID': workspaceId } : {}),
                'Content-Type': 'application/json',
            },
        })

    // Forward stored workspace ID so `/current` honours switched/invited workspaces.
    // On stale/deleted/revoked 400/403/404 during initial load, clear it and retry once —
    // except when 403 reports an admin-disabled workspace or during an explicit user switch.
    const response = await fetch(endpoint, requestInit(previousId))
    const shouldFallback =
        allowFallback &&
        Boolean(previousId) &&
        (response.status === 400 || response.status === 403 || response.status === 404) &&
        !(await isWorkspaceDisabledResponse(response))
    if (!shouldFallback) return response

    clearStoredWorkspaceId()
    return fetch(endpoint, requestInit(null))
}

async function resolveWorkspacePayload(
    response: Response,
    overrideWorkspaceId: string | undefined,
    explicitSwitch: boolean,
): Promise<any | null> {
    if (await followPendingInvitation(response)) return null
    if (!response.ok) {
        throw new Error('Failed to fetch workspace')
    }
    const data = await response.json()
    if (explicitSwitch && overrideWorkspaceId && data.id !== overrideWorkspaceId) {
        console.warn('Workspace switch refused: backend returned a different workspace')
        return null
    }
    return data
}

/** The workspace with this id as the server has it now; null when the answer is for no, or another, workspace.
 * It stores nothing and follows no invitation: a quiet read only looks. */
async function readShownWorkspace(token: string | null, id: string): Promise<Workspace | null> {
    const response = await fetchCurrentWorkspaceResponse(token, id, false)
    if (!response.ok) return null
    const data = await response.json()
    return data.id === id ? workspaceFrom(data) : null
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
    const { isSignedIn, getToken } = useAuth()
    const { organization } = useOrganization()
    const pathname = usePathname()
    const queryClient = useQueryClient()
    const [workspace, setWorkspace] = useState<Workspace | null>(null)
    const [isLoading, setIsLoading] = useState(true)
    const [error, setError] = useState<Error | null>(null)
    const fetchSeqRef = useRef(0)
    const settledSeqRef = useRef(0)
    const pendingSwitchResetRef = useRef<string | null>(null)

    const isAcceptInvitationRoute = ACCEPT_INVITATION_ROUTE.test(pathname || '')

    const fetchWorkspace = async (
        overrideWorkspaceId?: string,
        options?: { explicitSwitch?: boolean },
    ): Promise<boolean> => {
        const seq = ++fetchSeqRef.current
        const explicitSwitch = Boolean(options?.explicitSwitch)
        if (!isSignedIn) {
            setWorkspace(null)
            setIsLoading(false)
            return false
        }

        try {
            // Keep mounted pages and Theme/Look scopes intact during an explicit switch.
            if (!explicitSwitch || workspace === null) {
                setIsLoading(true)
            }
            const token = await getToken()
            const previousId = readStoredWorkspaceId()
            const targetId = overrideWorkspaceId ?? previousId
            const response = await fetchCurrentWorkspaceResponse(token, targetId, !explicitSwitch)
            if (seq !== fetchSeqRef.current) return false

            const data = await resolveWorkspacePayload(response, overrideWorkspaceId, explicitSwitch)
            if (!data || seq !== fetchSeqRef.current) return false

            const workspaceChanged = workspace !== null && data.id !== workspace.id
            // Persist localStorage and commit setWorkspace FIRST so React moves workspace-keyed
            // query observers from oldId to newId BEFORE resetting non-workspace-keyed queries.
            rememberWorkspace(data.id, queryClient, previousId, { skipInvalidate: explicitSwitch || workspaceChanged })
            if (workspaceChanged) {
                resetNonQueryWorkspaceStores()
                pendingSwitchResetRef.current = data.id
            }
            setWorkspace(workspaceFrom(data))
            setError(null)
            return true
        } catch (err) {
            if (seq !== fetchSeqRef.current) return false
            console.error('Error fetching workspace:', err)
            if (!explicitSwitch) {
                setError(err instanceof Error ? err : new Error('Unknown error'))
            }
            return false
        } finally {
            if (seq === fetchSeqRef.current) {
                settledSeqRef.current = seq
                setIsLoading(false)
            }
        }
    }

    useEffect(() => {
        const nextId = workspace?.id
        if (!nextId || pendingSwitchResetRef.current !== nextId) return
        pendingSwitchResetRef.current = null
        // React has committed workspace.id = nextId, so oldId-keyed observers are detached:
        // drop all unobserved old-workspace entries and reset only active queries not keyed on nextId.
        void queryClient.cancelQueries({ predicate: (q) => !queryKeyMentionsWorkspace(q.queryKey, nextId) })
        queryClient.removeQueries({ predicate: (q) => q.getObserversCount() === 0 })
        void queryClient.resetQueries({
            predicate: (q) => q.getObserversCount() > 0 && !queryKeyMentionsWorkspace(q.queryKey, nextId),
        })
    }, [workspace?.id, queryClient])

    useEffect(() => {
        if (typeof window === 'undefined' || isAcceptInvitationRoute) return
        const onStorage = (e: StorageEvent) => {
            if (e.key !== 'last_active_workspace' || !e.newValue || e.newValue === workspace?.id) return
            void fetchWorkspace(e.newValue, { explicitSwitch: true })
        }
        window.addEventListener('storage', onStorage)
        return () => window.removeEventListener('storage', onStorage)
    }, [workspace?.id, isAcceptInvitationRoute, isSignedIn])

    useEffect(() => {
        // Skip workspace fetch on the invitation acceptance route — that flow
        // owns workspace selection explicitly via /api/team/accept-invitation.
        // Without this guard, WorkspaceProvider races accept-invitation and
        // can auto-provision a personal workspace before consent fires.
        if (isAcceptInvitationRoute) {
            setIsLoading(false)
            return
        }
        void fetchWorkspace()
    }, [isSignedIn, organization?.id, isAcceptInvitationRoute])

    const refreshWorkspace = async () => {
        await fetchWorkspace()
    }

    const switchWorkspace = async (workspaceId: string): Promise<boolean> => {
        if (!workspaceId) return false
        if (workspaceId === workspace?.id) {
            // Cancel any in-flight switch/refresh to another workspace if the user switches back.
            settledSeqRef.current = ++fetchSeqRef.current
            setIsLoading(false)
            return true
        }
        return fetchWorkspace(workspaceId, { explicitSwitch: true })
    }

    const quietRefreshWorkspace = useQuietWorkspaceRead({
        shownId: workspace?.id ?? null,
        startedRef: fetchSeqRef,
        settledRef: settledSeqRef,
        read: async (id) => readShownWorkspace(await getToken(), id),
        apply: (next) => setWorkspace((current) => sameWorkspaceRead(current, next)),
    })

    return (
        <WorkspaceContext.Provider value={{
            workspace,
            isLoading,
            error,
            refreshWorkspace,
            quietRefreshWorkspace,
            switchWorkspace,
            // Fail-open while loading (workspace === null) so solo/local users
            // never see a flash of disabled chrome; the backend gates are the
            // enforcement — this flag is UI honesty for real viewers (G5).
            canEdit: workspace ? workspace.role !== 'viewer' : true,
        }}>
            {children}
        </WorkspaceContext.Provider>
    )
}
