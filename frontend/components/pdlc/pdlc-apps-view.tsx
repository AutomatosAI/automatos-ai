'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { FolderGit2, GitPullRequest } from 'lucide-react'

import { EmptyState, ErrorState, LoadingState, PageHeader, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import {
  getPdlcApprovalPolicy,
  getPdlcGithubLink,
  getPdlcProtection,
  listPdlcApps,
  listPdlcChanges,
  runPdlcBaseline,
  type PdlcApp,
  type PdlcAppLevel,
  type PdlcApprovalPolicy,
  type PdlcBranchProtection,
  type PdlcChangeSummary,
  type PdlcGithubLinkResponse,
  type PdlcModuleStatus,
} from '@/lib/api/pdlc'
import { PdlcAppEditor } from './pdlc-app-editor'
import { PdlcProvePrBar } from './pdlc-prove-pr-bar'
import { PdlcSettingsPanel } from './pdlc-settings-panel'

const LEVEL_BADGE: Record<PdlcAppLevel, { label: string; status: StatusVariant }> = {
  connected: { label: 'Connected', status: 'neutral' },
  checkable: { label: 'Checkable', status: 'success' },
  traceable: { label: 'Traceable', status: 'info' },
  releasable: { label: 'Releasable', status: 'primary' },
}

function AppCard({
  app,
  protection,
  onEdit,
  onBaselineDone,
}: {
  app: PdlcApp
  protection?: PdlcBranchProtection
  onEdit: () => void
  onBaselineDone: () => void
}) {
  const [commitSha, setCommitSha] = useState(app.main_baseline?.commit ?? '')
  const [running, setRunning] = useState(false)
  const [baselineMsg, setBaselineMsg] = useState<string | null>(null)
  const level = LEVEL_BADGE[app.level]

  const triggerBaseline = async () => {
    const clean = commitSha.trim()
    if (clean.length !== 40) {
      setBaselineMsg('Enter a full 40-character commit SHA from the protected branch.')
      return
    }
    setRunning(true)
    setBaselineMsg(null)
    try {
      const res = await runPdlcBaseline(app.id, { commit: clean })
      setBaselineMsg(res.status === 'running' ? 'Baseline check started in sandbox.' : `Baseline ${res.baseline?.outcome ?? 'recorded'}.`)
      onBaselineDone()
    } catch (err) {
      setBaselineMsg(err instanceof Error ? err.message : 'Baseline check failed.')
    } finally {
      setRunning(false)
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

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-3 text-xs">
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
        <div className="flex flex-wrap items-center gap-2">
          <Input
            aria-label={`Baseline commit SHA for ${app.name}`}
            className="h-8 w-52 font-mono text-xs"
            placeholder="40-char main commit SHA"
            value={commitSha}
            onChange={(e) => setCommitSha(e.target.value)}
            disabled={running}
          />
          <Button size="sm" variant="outline" disabled={running} onClick={() => void triggerBaseline()}>
            {running ? 'Running...' : 'Run main baseline'}
          </Button>
        </div>
      </div>
      {baselineMsg && <p role="status" className="text-xs text-muted-foreground">{baselineMsg}</p>}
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

export interface PdlcAppsViewProps {
  moduleStatus?: PdlcModuleStatus
}

/** Main PDLC Apps page: connect/configure apps, prove a PR, inspect recent changes, and manage policy/GitHub link. */
export function PdlcAppsView({ moduleStatus }: PdlcAppsViewProps) {
  const wsCtx = useWorkspaceOptional()
  const role = wsCtx?.workspace?.role ?? 'viewer'
  const canManage = role === 'owner' || role === 'admin'

  const [apps, setApps] = useState<PdlcApp[]>([])
  const [protections, setProtections] = useState<Record<string, PdlcBranchProtection>>({})
  const [changes, setChanges] = useState<PdlcChangeSummary[]>([])
  const [policy, setPolicy] = useState<PdlcApprovalPolicy | null>(null)
  const [githubLink, setGithubLink] = useState<PdlcGithubLinkResponse | null>(null)
  const [editing, setEditing] = useState<PdlcApp | 'new' | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<unknown>(null)

  const loadAll = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [appRes, changeRes, polRes, linkRes] = await Promise.all([
        listPdlcApps(),
        listPdlcChanges(20),
        getPdlcApprovalPolicy(),
        getPdlcGithubLink(),
      ])
      setApps(appRes.items)
      setChanges(changeRes.items)
      setPolicy(polRes)
      setGithubLink(linkRes)
      const protPairs = await Promise.all(
        appRes.items.map(async (item) => {
          try {
            return [item.id, await getPdlcProtection(item.id)] as const
          } catch {
            return null
          }
        }),
      )
      setProtections(Object.fromEntries(protPairs.filter((p): p is readonly [string, PdlcBranchProtection] => p !== null)))
    } catch (err) {
      setError(err)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadAll()
  }, [loadAll])

  if (loading && apps.length === 0 && !policy) {
    return <LoadingState variant="page" label="Loading PDLC apps" />
  }
  if (error && apps.length === 0) {
    return <ErrorState error={error} onRetry={() => void loadAll()} />
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="PDLC"
        title="Apps &"
        titleAccent="Change Proofs"
        subtitle="Connect repositories, verify branch protection, and prove pull requests in isolated sandboxes."
        actions={<Button onClick={() => setEditing('new')}>Connect app</Button>}
      />

      {moduleStatus && !moduleStatus.sandboxes_enabled && (
        <div role="status" className="rounded-xl border border-warning/40 bg-warning/10 p-4 text-sm text-foreground">
          Coding sandboxes are currently turned off for this install. Apps and policies remain readable, and checks will run once an operator enables sandboxes.
        </div>
      )}

      <PdlcProvePrBar apps={apps} onStarted={() => void loadAll()} />

      {editing && (
        <PdlcAppEditor
          existing={editing === 'new' ? null : editing}
          onCancel={() => setEditing(null)}
          onSaved={() => {
            setEditing(null)
            void loadAll()
          }}
        />
      )}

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
                onEdit={() => setEditing(app)}
                onBaselineDone={() => void loadAll()}
              />
            ))}
          </div>
        )}
      </section>

      <RecentChangesSection changes={changes} />

      <PdlcSettingsPanel
        policy={policy}
        githubLink={githubLink}
        canManage={canManage}
        onPolicyChange={setPolicy}
        onGithubLinkChange={setGithubLink}
      />
    </div>
  )
}
