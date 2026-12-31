'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import { FolderGit2, GitPullRequest } from 'lucide-react'

import { EmptyState, ErrorState, LoadingState, PageHeader, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import {
  getPdlcApprovalPolicy,
  getPdlcGithubLink,
  getPdlcProtection,
  listPdlcApps,
  listPdlcChanges,
  runPdlcBaseline,
  verifyPdlcAppReleasable,
  verifyPdlcAppTraceable,
  type PdlcApp,
  type PdlcAppLevel,
  type PdlcApprovalPolicy,
  type PdlcBranchProtection,
  type PdlcChangeSummary,
  type PdlcGithubLinkResponse,
  type PdlcModuleStatus,
} from '@/lib/api/pdlc'
import { PdlcAppEditor } from './pdlc-app-editor'
import { PdlcBlueprintPanel } from './pdlc-blueprint-panel'
import { PdlcDeployTargetsPanel } from './pdlc-deploy-targets-panel'
import { PdlcEnvironmentsPanel } from './pdlc-environments-panel'
import { PdlcProvePrBar } from './pdlc-prove-pr-bar'
import { PdlcCompoundQueueTab } from './pdlc-compound-queue-tab'
import { PdlcReviewBotPanel } from './pdlc-review-bot-panel'
import { PdlcSettingsPanel } from './pdlc-settings-panel'
import { PdlcTicketBar } from './pdlc-ticket-bar'

const LEVEL_BADGE: Record<PdlcAppLevel, { label: string; status: StatusVariant }> = {
  connected: { label: 'Connected', status: 'neutral' },
  checkable: { label: 'Checkable', status: 'info' },
  traceable: { label: 'Traceable', status: 'info' },
  releasable: { label: 'Releasable', status: 'success' },
}

const MAX_BASELINE_POLLS = 120
const DEFAULT_BASELINE_POLL_MS = 2000

function waitWithRef(ms: number, timerRef: { current: ReturnType<typeof setTimeout> | null }): Promise<void> {
  return new Promise((resolve) => {
    timerRef.current = setTimeout(() => {
      timerRef.current = null
      resolve()
    }, ms)
  })
}

function extractApiError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

function AppLevelVerifyControls({
  app,
  canManage,
  pollMs,
  onVerified,
}: {
  app: PdlcApp
  canManage: boolean
  pollMs: number
  onVerified: () => void
}) {
  const [verifyingTraceable, setVerifyingTraceable] = useState(false)
  const [verifyingReleasable, setVerifyingReleasable] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const mountedRef = useRef(true)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current)
        timerRef.current = null
      }
    }
  }, [])

  const showTraceable =
    canManage &&
    app.level === 'checkable' &&
    Boolean(app.runbook_path?.trim()) &&
    Boolean(app.alert_rules_path?.trim())
  const showReleasable =
    canManage &&
    (app.level === 'checkable' || app.level === 'traceable') &&
    Boolean(app.release_executor_name?.trim()) &&
    Boolean(app.release_template_name?.trim())

  if (!showTraceable && !showReleasable) return null

  const handleVerifyTraceable = async () => {
    setVerifyingTraceable(true)
    setErrorMsg(null)
    setStatusMsg('Verifying runbook and alert rules in sandbox...')
    let runId: string | undefined
    let pinnedCommit: string | undefined
    try {
      for (let attempt = 0; attempt < MAX_BASELINE_POLLS; attempt += 1) {
        const body: { run_id?: string; commit?: string } = {}
        if (runId) body.run_id = runId
        if (pinnedCommit) body.commit = pinnedCommit
        const res = await verifyPdlcAppTraceable(
          app.id,
          Object.keys(body).length > 0 ? body : undefined,
        )
        if (!mountedRef.current) return
        runId = res.run_id
        pinnedCommit = res.commit ?? pinnedCommit
        if (res.status === 'completed') {
          if (res.verified) {
            setStatusMsg(
              res.promoted
                ? 'Traceable check passed — app promoted to traceable.'
                : 'Traceable check passed.',
            )
            onVerified()
          } else {
            setStatusMsg(null)
            setErrorMsg(res.check?.why || res.check?.error || 'Alert rules or runbook verification failed.')
          }
          return
        }
        if (pollMs > 0) {
          await waitWithRef(pollMs, timerRef)
          if (!mountedRef.current) return
        }
      }
      if (mountedRef.current) {
        setStatusMsg(null)
        setErrorMsg('Traceable verification is still running. Try again shortly.')
      }
    } catch (err) {
      if (mountedRef.current) {
        setStatusMsg(null)
        setErrorMsg(extractApiError(err, 'Traceable verification failed.'))
      }
    } finally {
      if (mountedRef.current) setVerifyingTraceable(false)
    }
  }

  const handleVerifyReleasable = async () => {
    setVerifyingReleasable(true)
    setErrorMsg(null)
    setStatusMsg('Checking signed build provenance and release Executor readiness...')
    try {
      const res = await verifyPdlcAppReleasable(app.id)
      if (!mountedRef.current) return
      if (res.verified) {
        setStatusMsg(
          res.promoted
            ? 'Releasable readiness verified — app promoted to releasable.'
            : 'Releasable readiness verified.',
        )
        onVerified()
      } else {
        setStatusMsg(null)
        setErrorMsg(
          res.reasons.length > 0
            ? res.reasons.join(' ')
            : 'App did not pass releasable readiness checks.',
        )
      }
    } catch (err) {
      if (mountedRef.current) {
        setStatusMsg(null)
        setErrorMsg(extractApiError(err, 'Releasable verification failed.'))
      }
    } finally {
      if (mountedRef.current) setVerifyingReleasable(false)
    }
  }

  return (
    <div className="space-y-1.5 border-t border-border pt-3 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        {showTraceable && (
          <Button
            size="sm"
            variant="outline"
            disabled={verifyingTraceable || verifyingReleasable}
            onClick={() => void handleVerifyTraceable()}
          >
            {verifyingTraceable ? 'Verifying traceable...' : 'Verify traceable'}
          </Button>
        )}
        {showReleasable && (
          <Button
            size="sm"
            variant="outline"
            disabled={verifyingReleasable || verifyingTraceable}
            onClick={() => void handleVerifyReleasable()}
          >
            {verifyingReleasable ? 'Verifying releasable...' : 'Verify releasable'}
          </Button>
        )}
      </div>
      {statusMsg && !errorMsg && <p role="status" className="text-muted-foreground">{statusMsg}</p>}
      {errorMsg && <p role="alert" className="text-destructive">{errorMsg}</p>}
    </div>
  )
}

function AppCard({
  app,
  protection,
  canManage,
  baselinePollMs,
  onEdit,
  onBaselineDone,
}: {
  app: PdlcApp
  protection?: PdlcBranchProtection
  canManage: boolean
  baselinePollMs: number
  onEdit: () => void
  onBaselineDone: () => void
}) {
  const [commitSha, setCommitSha] = useState(app.main_baseline?.commit ?? '')
  const [running, setRunning] = useState(false)
  const [pendingRun, setPendingRun] = useState<{ commit: string; runId: string } | null>(null)
  const [baselineMsg, setBaselineMsg] = useState<string | null>(null)
  const [baselineError, setBaselineError] = useState<string | null>(null)
  const mountedRef = useRef(true)
  const baselineTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const level = LEVEL_BADGE[app.level]

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (baselineTimerRef.current !== null) {
        clearTimeout(baselineTimerRef.current)
        baselineTimerRef.current = null
      }
    }
  }, [])

  const triggerBaseline = async (resume?: { commit: string; runId: string }) => {
    const clean = (resume?.commit ?? commitSha).trim()
    if (clean.length !== 40) {
      setBaselineError('Enter a full 40-character commit SHA from the protected branch.')
      return
    }
    setRunning(true)
    setBaselineError(null)
    setBaselineMsg('Running main baseline check in sandbox...')
    let activeRunId = resume?.runId
    try {
      for (let attempt = 0; attempt < MAX_BASELINE_POLLS; attempt += 1) {
        const res = await runPdlcBaseline(app.id, { commit: clean, ...(activeRunId ? { run_id: activeRunId } : {}) })
        if (!mountedRef.current) return
        activeRunId = res.run_id
        setPendingRun({ commit: clean, runId: res.run_id })
        if (res.status === 'completed') {
          setPendingRun(null)
          setBaselineMsg(`Baseline ${res.baseline?.outcome ?? 'recorded'}.`)
          onBaselineDone()
          return
        }
        if (baselinePollMs > 0) {
          await waitWithRef(baselinePollMs, baselineTimerRef)
          if (!mountedRef.current) return
        }
      }
      if (mountedRef.current) {
        setBaselineError('Baseline check is still running. Click Retry resume to continue polling.')
      }
    } catch (err) {
      if (mountedRef.current) {
        setBaselineError(err instanceof Error ? err.message : 'Baseline check failed.')
      }
    } finally {
      if (mountedRef.current) setRunning(false)
    }
  }

  return (
    <article aria-label={app.name} className="rounded-xl border border-border bg-card p-4 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-semibold text-foreground">{app.name}</h3>
            <StatusBadge status={level.status}>{level.label}</StatusBadge>
            {protection && (
              <StatusBadge status={protection.protected ? 'success' : 'warning'}>
                {protection.protected ? 'Protected' : 'Not protected'}
              </StatusBadge>
            )}
            {app.container_build_enabled && <StatusBadge status="info">Container build</StatusBadge>}
            {app.merge_enabled && <StatusBadge status="primary">Merge enabled</StatusBadge>}
          </div>
          <p className="text-xs font-mono text-muted-foreground">
            {app.repository} · folder {app.folder} · branch {app.default_branch}
          </p>
        </div>
        <Button size="sm" variant="outline" onClick={onEdit}>Edit</Button>
      </div>

      {protection && !protection.protected && protection.missing_reasons.length > 0 && (
        <div role="alert" className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs space-y-1">
          <p className="font-medium text-foreground">Branch protection is incomplete ({protection.expected_check_name}):</p>
          <ul className="list-disc pl-4 space-y-0.5 text-muted-foreground">
            {protection.missing_reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-3 text-xs">
        <div className="text-muted-foreground">
          {app.main_baseline ? (
            <span>
              Main baseline: <strong className="text-foreground">{app.main_baseline.outcome}</strong>
              {' · '}
              {app.main_baseline.counted ? `${app.main_baseline.tests_run} tests` : 'uncounted'}
              {' · '}
              <span className="font-mono">{app.main_baseline.commit.slice(0, 8)}</span>
            </span>
          ) : (
            <span>No main baseline recorded yet.</span>
          )}
        </div>
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2 sm:justify-end">
          <Input
            aria-label={`Baseline commit SHA for ${app.name}`}
            className="h-8 min-w-0 flex-1 font-mono text-xs sm:min-w-[280px]"
            placeholder={`40-char commit SHA on ${app.default_branch}`}
            value={commitSha}
            onChange={(e) => setCommitSha(e.target.value)}
            disabled={running}
          />
          <Button size="sm" variant="outline" disabled={running} onClick={() => void triggerBaseline()}>
            {running ? 'Running...' : 'Run main baseline'}
          </Button>
          {pendingRun && !running && (
            <Button size="sm" variant="outline" onClick={() => void triggerBaseline(pendingRun)}>
              Retry resume
            </Button>
          )}
        </div>
      </div>
      {baselineMsg && !baselineError && <p role="status" className="text-xs text-muted-foreground">{baselineMsg}</p>}
      {baselineError && <p role="alert" className="text-xs text-destructive">{baselineError}</p>}
      <AppLevelVerifyControls
        app={app}
        canManage={canManage}
        pollMs={baselinePollMs}
        onVerified={onBaselineDone}
      />
      <PdlcEnvironmentsPanel appId={app.id} appName={app.name} canManage={canManage} />
      <PdlcBlueprintPanel appId={app.id} appName={app.name} canManage={canManage} />
    </article>
  )
}

function RecentChangesSection({ changes }: { changes: readonly PdlcChangeSummary[] }) {
  return (
    <section aria-label="Recent pull request proofs" className="space-y-3">
      <h2 className="text-lg font-semibold text-foreground">Recent changes</h2>
      {changes.length === 0 ? (
        <EmptyState icon={GitPullRequest} title="No pull request proofs yet" description="Paste a GitHub pull request URL above to run checks, evaluate risk, and collect approvals." />
      ) : (
        <div className="divide-y divide-border rounded-xl border border-border bg-card">
          {changes.map((item) => (
            <Link
              key={item.run_id}
              href={`/pdlc/changes/${encodeURIComponent(item.run_id)}`}
              className="flex flex-wrap items-center justify-between gap-2 p-3.5 hover:bg-accent/40 transition-colors"
            >
              <div className="min-w-0 space-y-0.5">
                <p className="text-sm font-medium text-foreground truncate">{item.about || item.title}</p>
                <p className="text-xs font-mono text-muted-foreground">
                  {item.commit ? item.commit.slice(0, 10) : 'pending'} · {item.state}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {item.risk_tier && (
                  <StatusBadge status={item.risk_tier === 'sensitive' ? 'error' : item.risk_tier === 'standard' ? 'warning' : 'info'}>
                    {item.risk_tier}
                  </StatusBadge>
                )}
                {item.check_outcome && (
                  <StatusBadge status={item.check_outcome === 'passed' ? 'success' : item.check_outcome === 'failed' ? 'error' : 'warning'}>
                    {item.check_outcome}
                  </StatusBadge>
                )}
              </div>
            </Link>
          ))}
        </div>
      )}
    </section>
  )
}

export type PdlcTab = 'apps' | 'targets' | 'clusters' | 'reviews' | 'compound'

export interface PdlcAppsViewProps {
  moduleStatus?: PdlcModuleStatus
  baselinePollMs?: number
  initialTab?: PdlcTab
}

/** Main PDLC Apps page: connect/configure apps, prove a PR, inspect recent changes, and manage policy/GitHub link. */
function PdlcStatusBanners({
  error,
  sandboxesEnabled,
  onRetry,
}: {
  error: unknown
  sandboxesEnabled: boolean | undefined
  onRetry: () => void
}) {
  return (
    <>
      {error ? (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
          <span>{error instanceof Error ? error.message : 'Could not refresh PDLC data.'}</span>
          <Button size="sm" variant="outline" onClick={onRetry}>Retry</Button>
        </div>
      ) : null}
      {sandboxesEnabled === false && (
        <div role="status" className="rounded-xl border border-warning/40 bg-warning/10 p-4 text-sm text-foreground">
          Coding sandboxes are currently turned off for this install. Apps and policies remain readable, and checks will run once an operator enables sandboxes.
        </div>
      )}
    </>
  )
}

async function fetchOptionalGithubLink(): Promise<{
  link: PdlcGithubLinkResponse | null
  unavailable: string | null
}> {
  try {
    return { link: await getPdlcGithubLink(), unavailable: null }
  } catch (err) {
    if ((err as { status?: number })?.status === 403) {
      return { link: null, unavailable: extractApiError(err, 'Pair this browser to link your GitHub account.') }
    }
    throw err
  }
}

function ConnectedAppsSection({
  apps,
  protections,
  canManage,
  baselinePollMs,
  onEdit,
  onBaselineDone,
}: {
  apps: PdlcApp[]
  protections: Record<string, PdlcBranchProtection>
  canManage: boolean
  baselinePollMs: number
  onEdit: (app: PdlcApp) => void
  onBaselineDone: () => void
}) {
  return (
    <section aria-label="Connected apps" className="space-y-3">
      <h2 className="text-lg font-semibold text-foreground">Connected apps</h2>
      {apps.length === 0 ? (
        <EmptyState
          icon={FolderGit2}
          title="No apps connected yet"
          description="Connect a repository to detect setup and check commands from its protected branch."
        />
      ) : (
        <div className="space-y-3">
          {apps.map((app) => (
            <AppCard
              key={app.id}
              app={app}
              protection={protections[app.id]}
              canManage={canManage}
              baselinePollMs={baselinePollMs}
              onEdit={() => onEdit(app)}
              onBaselineDone={onBaselineDone}
            />
          ))}
        </div>
      )}
    </section>
  )
}

const VALID_PDLC_TABS = new Set<string>(['apps', 'targets', 'reviews', 'compound'])
const PDLC_TAB_HREF: Readonly<Record<string, string>> = {
  apps: '/pdlc',
  targets: '/pdlc/targets',
  reviews: '/pdlc/reviews',
  compound: '/pdlc/compound',
}

function normalizePdlcTab(tab?: string | null): string | null {
  if (!tab) return null
  const mapped = tab === 'clusters' ? 'targets' : tab
  return VALID_PDLC_TABS.has(mapped) ? mapped : null
}

function resolveInitialPdlcTab(initialTab?: PdlcTab): string {
  const fromProp = normalizePdlcTab(initialTab)
  if (fromProp) return fromProp
  if (typeof window === 'undefined') return 'apps'
  return normalizePdlcTab(new URLSearchParams(window.location.search).get('tab')) ?? 'apps'
}

function useScrollIntoViewOnOpen(active: boolean, trigger: number, focusSelector?: string) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!active) return
    const el = containerRef.current
    if (!el) return
    if (typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
    const target = focusSelector ? el.querySelector<HTMLElement>(focusSelector) : null
    if (target && typeof target.focus === 'function') {
      target.focus({ preventScroll: true })
    }
  }, [active, trigger, focusSelector])
  return containerRef
}

function usePdlcAppsData() {
  const [apps, setApps] = useState<PdlcApp[]>([])
  const [protections, setProtections] = useState<Record<string, PdlcBranchProtection>>({})
  const [changes, setChanges] = useState<PdlcChangeSummary[]>([])
  const [policy, setPolicy] = useState<PdlcApprovalPolicy | null>(null)
  const [githubLink, setGithubLink] = useState<PdlcGithubLinkResponse | null>(null)
  const [githubLinkUnavailable, setGithubLinkUnavailable] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<unknown>(null)
  const loadGenRef = useRef(0)

  const loadAll = useCallback(async () => {
    const gen = ++loadGenRef.current
    setLoading(true)
    setError(null)
    try {
      const [appRes, changeRes, polRes, linkResult] = await Promise.all([
        listPdlcApps(), listPdlcChanges(20), getPdlcApprovalPolicy(), fetchOptionalGithubLink(),
      ])
      if (gen !== loadGenRef.current) return
      setApps(appRes.items)
      setChanges(changeRes.items)
      setPolicy(polRes)
      setGithubLink(linkResult.link)
      setGithubLinkUnavailable(linkResult.unavailable)
      const protPairs = await Promise.all(
        appRes.items.map(async (item) => {
          try {
            return [item.id, await getPdlcProtection(item.id)] as const
          } catch {
            return null
          }
        }),
      )
      if (gen !== loadGenRef.current) return
      setProtections(Object.fromEntries(protPairs.filter((p): p is readonly [string, PdlcBranchProtection] => p !== null)))
    } catch (err) {
      if (gen === loadGenRef.current) setError(err)
    } finally {
      if (gen === loadGenRef.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadAll()
  }, [loadAll])

  return {
    apps, protections, changes, policy, setPolicy, githubLink, setGithubLink,
    githubLinkUnavailable, loading, error, loadAll,
  }
}

export function PdlcAppsView({
  moduleStatus,
  baselinePollMs = DEFAULT_BASELINE_POLL_MS,
  initialTab,
}: PdlcAppsViewProps) {
  const router = useRouter()
  const wsCtx = useWorkspaceOptional()
  const role = wsCtx?.workspace?.role ?? 'viewer'
  const canManage = role === 'owner' || role === 'admin'
  const {
    apps, protections, changes, policy, setPolicy, githubLink, setGithubLink,
    githubLinkUnavailable, loading, error, loadAll,
  } = usePdlcAppsData()

  const [editing, setEditing] = useState<PdlcApp | 'new' | null>(null)
  const [editorFocusTick, setEditorFocusTick] = useState(0)
  const [activeTab, setActiveTab] = useState<string>(() => resolveInitialPdlcTab(initialTab))
  const isInitialLoading = loading && apps.length === 0 && !policy
  const editorRef = useScrollIntoViewOnOpen(Boolean(editing) && !isInitialLoading, editorFocusTick, '#pdlc-app-name')
  const selectTab = (nextTab: string) => {
    setActiveTab(nextTab)
    const targetHref = PDLC_TAB_HREF[nextTab]
    if (targetHref && typeof window !== 'undefined' && window.location.pathname !== targetHref) {
      router.replace(targetHref as never)
    }
  }
  const openEditor = (target: PdlcApp | 'new') => {
    setActiveTab('apps')
    setEditing(target)
    setEditorFocusTick((n) => n + 1)
    if (typeof window !== 'undefined' && window.location.pathname !== PDLC_TAB_HREF.apps) {
      const nextHref = target === 'new' ? `${PDLC_TAB_HREF.apps}?open=connect` : PDLC_TAB_HREF.apps
      router.replace(nextHref as never)
    }
  }

  useEffect(() => {
    const normalized = normalizePdlcTab(initialTab)
    if (normalized) setActiveTab(normalized)
  }, [initialTab])

  const consumedOpenQueryRef = useRef(false)
  useEffect(() => {
    if (consumedOpenQueryRef.current || typeof window === 'undefined') return
    const params = new URLSearchParams(window.location.search)
    if (params.get('open') !== 'connect') return
    consumedOpenQueryRef.current = true
    setActiveTab('apps')
    setEditing('new')
    setEditorFocusTick((n) => n + 1)
    params.delete('open')
    const qs = params.toString()
    router.replace((qs ? `${window.location.pathname}?${qs}` : window.location.pathname) as never)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- run once on mount to consume ?open=connect
  }, [])

  if (isInitialLoading) {
    return <LoadingState variant="page" label="Loading PDLC apps" />
  }
  if (error && apps.length === 0 && !policy) {
    return <ErrorState error={error} onRetry={() => void loadAll()} />
  }

  return (
    <div className="space-y-6 pb-24">
      <PageHeader
        eyebrow="PDLC"
        title="Apps &"
        titleAccent="Change Proofs"
        subtitle="Connect repositories, verify branch protection, and prove pull requests in isolated sandboxes."
        actions={
          <Button onClick={() => openEditor('new')}>
            Connect app
          </Button>
        }
      />

      <Tabs value={activeTab} onValueChange={selectTab} className="space-y-4">
        <TabsList aria-label="PDLC sections">
          <TabsTrigger value="apps">Apps &amp; Change Proofs</TabsTrigger>
          <TabsTrigger value="targets">Deploy Targets</TabsTrigger>
          <TabsTrigger value="reviews">PR Review Bot</TabsTrigger>
          <TabsTrigger value="compound">Compound Learnings</TabsTrigger>
        </TabsList>

        <TabsContent value="apps" forceMount className="space-y-6 mt-0 data-[state=inactive]:hidden">
          <PdlcStatusBanners
            error={error}
            sandboxesEnabled={moduleStatus?.sandboxes_enabled}
            onRetry={() => void loadAll()}
          />

          {editing && (
            <div ref={editorRef} data-testid="pdlc-app-editor-anchor">
              <PdlcAppEditor
                key={editing === 'new' ? 'new' : editing.id}
                existing={editing === 'new' ? null : editing}
                canManage={canManage}
                onCancel={() => setEditing(null)}
                onSaved={() => {
                  setEditing(null)
                  void loadAll()
                }}
              />
            </div>
          )}

          <div className="grid gap-4 xl:grid-cols-2">
            <PdlcProvePrBar apps={apps} onStarted={() => void loadAll()} />
            <PdlcTicketBar apps={apps} onStarted={() => void loadAll()} />
          </div>

          <ConnectedAppsSection
            apps={apps}
            protections={protections}
            canManage={canManage}
            baselinePollMs={baselinePollMs}
            onEdit={(app) => openEditor(app)}
            onBaselineDone={() => void loadAll()}
          />

          <RecentChangesSection changes={changes} />

          <PdlcSettingsPanel
            policy={policy}
            githubLink={githubLink}
            githubLinkUnavailable={githubLinkUnavailable}
            canManage={canManage}
            onPolicyChange={setPolicy}
            onGithubLinkChange={setGithubLink}
          />
        </TabsContent>

        <TabsContent value="targets" className="mt-0">
          {activeTab === 'targets' && <PdlcDeployTargetsPanel canManage={canManage} />}
        </TabsContent>

        <TabsContent value="reviews" className="mt-0">
          {activeTab === 'reviews' && <PdlcReviewBotPanel apps={apps} />}
        </TabsContent>

        <TabsContent value="compound" className="mt-0">
          {activeTab === 'compound' && <PdlcCompoundQueueTab />}
        </TabsContent>
      </Tabs>
    </div>
  )
}
