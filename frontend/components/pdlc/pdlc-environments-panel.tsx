'use client'

/**
 * PRD-326 Wave 1 (US-104) — PDLC Environments Panel.
 * Displays ordered `dev` / `stg` / `prod` environment cards with guardrail mode badges
 * (`sandbox` / `allowlist` / `live`), deploy bridge badge, "Apply 3-Stage Preset" action,
 * and inline Promote form backed by `/api/v1/pdlc/apps/{app_id}/environments*`.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Layers, Rocket, ShieldCheck } from 'lucide-react'

import { ErrorNote, type ErrorNoteText, LoadFailedNote, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  applyPdlcEnvPreset,
  getPdlcAppEnvironments,
  promotePdlcEnvironment,
  type PdlcAppEnvironment,
  type PdlcAppEnvironmentsResponse,
  type PdlcGuardrailMode,
} from '@/lib/api/pdlc-environments'
import { errorText } from '@/lib/error-text'

const GUARDRAIL_BADGE: Record<PdlcGuardrailMode, { label: string; status: StatusVariant }> = {
  sandbox: { label: 'sandbox', status: 'info' },
  allowlist: { label: 'allowlist', status: 'warning' },
  live: { label: 'live', status: 'success' },
}

function shortDigest(digest: string | null | undefined): string {
  if (!digest) return 'not deployed'
  return digest.length > 22 ? `${digest.slice(0, 19)}…` : digest
}

function PromoteInlineForm({
  appId,
  env,
  onPromoted,
  onCancel,
}: {
  readonly appId: string
  readonly env: PdlcAppEnvironment
  readonly onPromoted: (msg: string) => void
  readonly onCancel: () => void
}) {
  const [digest, setDigest] = useState('')
  const [commitSha, setCommitSha] = useState('')
  const [sourceRunId, setSourceRunId] = useState('')
  const [grantId, setGrantId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const cleanDigest = digest.trim()
    const cleanSha = commitSha.trim()
    const cleanRunId = sourceRunId.trim()
    if (!cleanDigest || !cleanSha) {
      setError('Image digest (sha256:…) and commit SHA are required.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const parsedGrant = grantId.trim() ? Number(grantId.trim()) : undefined
      const promo = await promotePdlcEnvironment(appId, env.env_name, {
        image_digest: cleanDigest,
        commit_sha: cleanSha,
        ...(cleanRunId ? { source_run_id: cleanRunId } : {}),
        ...(parsedGrant && Number.isSafeInteger(parsedGrant) ? { approval_grant_id: parsedGrant } : {}),
      })
      const suffix = promo?.gitops_pr_url ? ` (${promo.gitops_pr_url})` : ''
      onPromoted(`Promotion to ${env.env_name} started: ${promo?.status ?? 'queued'}${suffix}.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : `Could not promote to ${env.env_name}.`)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      data-testid={`promote-form-${env.env_name}`}
      className="mt-2 space-y-2 border-t border-border pt-2"
    >
      <Input
        aria-label={`Image digest for ${env.env_name}`}
        className="h-8 font-mono text-xs"
        placeholder="sha256:…"
        value={digest}
        onChange={(e) => setDigest(e.target.value)}
        disabled={busy}
      />
      <Input
        aria-label={`Commit SHA for ${env.env_name}`}
        className="h-8 font-mono text-xs"
        placeholder="40-char commit SHA"
        value={commitSha}
        onChange={(e) => setCommitSha(e.target.value)}
        disabled={busy}
      />
      <Input
        aria-label={`Source run ID for ${env.env_name}`}
        className="h-8 font-mono text-xs"
        placeholder={env.require_human_approval ? 'Source run UUID (required for prod scorecard)' : 'Source run UUID (optional)'}
        value={sourceRunId}
        onChange={(e) => setSourceRunId(e.target.value)}
        disabled={busy}
      />
      {env.require_human_approval && (
        <Input
          aria-label={`Approval grant ID for ${env.env_name}`}
          className="h-8 font-mono text-xs"
          placeholder="Approval grant ID (required for prod)"
          value={grantId}
          onChange={(e) => setGrantId(e.target.value)}
          disabled={busy}
        />
      )}
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" size="sm" disabled={busy}>
          {busy ? 'Promoting…' : `Promote to ${env.env_name}`}
        </Button>
        <Button type="button" size="sm" variant="outline" disabled={busy} onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </form>
  )
}

function EnvironmentStageCard({
  appId,
  env,
  canManage,
  promoting,
  onTogglePromote,
  onPromoted,
}: {
  readonly appId: string
  readonly env: PdlcAppEnvironment
  readonly canManage: boolean
  readonly promoting: boolean
  readonly onTogglePromote: () => void
  readonly onPromoted: (msg: string) => void
}) {
  const guardrail = GUARDRAIL_BADGE[env.guardrail_mode] ?? { label: env.guardrail_mode, status: 'neutral' as const }
  return (
    <div
      data-testid={`env-card-${env.env_name}`}
      className="rounded-lg border border-border bg-muted/20 p-3 space-y-2 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="font-semibold uppercase tracking-wide text-foreground">{env.env_name}</span>
        <StatusBadge status={guardrail.status}>{guardrail.label}</StatusBadge>
      </div>
      <dl className="space-y-1 text-muted-foreground">
        <div className="flex justify-between gap-2">
          <dt>Namespace</dt>
          <dd className="font-mono text-foreground">{env.namespace}</dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt>Replicas</dt>
          <dd className="font-mono text-foreground">{env.replicas}</dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt>Digest</dt>
          <dd className="font-mono text-foreground">{shortDigest(env.last_deployed_digest)}</dd>
        </div>
      </dl>
      {env.require_human_approval && (
        <p className="flex items-center gap-1 text-warning">
          <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
          Human approval required
        </p>
      )}
      {canManage && !promoting && (
        <Button type="button" size="sm" variant="outline" className="w-full gap-1.5" onClick={onTogglePromote}>
          <Rocket className="h-3.5 w-3.5" />
          Promote
        </Button>
      )}
      {canManage && promoting && (
        <PromoteInlineForm
          appId={appId}
          env={env}
          onPromoted={onPromoted}
          onCancel={onTogglePromote}
        />
      )}
    </div>
  )
}

export interface PdlcEnvironmentsPanelProps {
  readonly appId: string
  readonly appName: string
  readonly canManage: boolean
  readonly initialData?: PdlcAppEnvironmentsResponse | null
}

export function PdlcEnvironmentsPanel({
  appId,
  appName,
  canManage,
  initialData = null,
}: PdlcEnvironmentsPanelProps) {
  const [data, setData] = useState<PdlcAppEnvironmentsResponse | null>(initialData)
  const [loading, setLoading] = useState(!initialData)
  const [applyingPreset, setApplyingPreset] = useState(false)
  const [activePromoteEnv, setActivePromoteEnv] = useState<string | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
  const [loadError, setLoadError] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    const failed = `Could not load the environments for ${appName}.`
    try {
      const res = await getPdlcAppEnvironments(appId)
      if (gen !== reqGenRef.current) return
      const loaded = Array.isArray(res?.environments)
      if (loaded) setData(res)
      setLoadError(loaded ? null : errorText(null, failed))
    } catch (err) {
      if (gen === reqGenRef.current) setLoadError(errorText(err, failed))
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [appId, appName])

  useEffect(() => {
    if (!initialData) void load()
  }, [initialData, load])

  const handleApplyPreset = async () => {
    setApplyingPreset(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const next = await applyPdlcEnvPreset(appId, 'three_stage_k8s')
      setData(next)
      setLoadError(null)
      setStatusMsg('Applied 3-stage Kubernetes preset (dev → stg → prod).')
    } catch (err) {
      setErrorMsg(errorText(err, 'Could not apply 3-stage preset.'))
    } finally {
      setApplyingPreset(false)
    }
  }

  const envs = [...(data?.environments ?? [])].sort((a, b) => a.stage_order - b.stage_order)

  return (
    <section
      aria-label={`Environments for ${appName}`}
      data-testid={`pdlc-environments-panel-${appId}`}
      className="border-t border-border pt-3 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Layers className="h-4 w-4 text-primary" aria-hidden="true" />
          <h4 className="text-xs font-semibold text-foreground">Environments</h4>
          {data?.deploy_bridge_mode && (
            <StatusBadge status="info" data-testid="deploy-bridge-badge">
              {data.deploy_bridge_mode}
            </StatusBadge>
          )}
          {data?.env_preset && <StatusBadge status="neutral">{data.env_preset}</StatusBadge>}
        </div>
        {canManage && data && (
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={applyingPreset}
            onClick={() => void handleApplyPreset()}
          >
            {applyingPreset ? 'Applying…' : 'Apply 3-Stage Preset'}
          </Button>
        )}
      </div>

      {statusMsg && <p role="status" className="text-xs text-muted-foreground">{statusMsg}</p>}
      <ErrorNote error={errorMsg} />
      <LoadFailedNote error={loadError} loading={loading} onRetry={() => void load()} />

      {loading && envs.length === 0 ? (
        <p className="text-xs text-muted-foreground">Loading environments…</p>
      ) : !data ? null : envs.length === 0 ? (
        <p className="text-xs text-muted-foreground">
          No environments configured yet.{' '}
          {canManage ? 'Apply the 3-stage preset to seed dev, stg, and prod.' : 'Ask a workspace admin to set them up.'}
        </p>
      ) : (
        <div className="grid gap-3 md:grid-cols-3">
          {envs.map((env) => (
            <EnvironmentStageCard
              key={env.env_name}
              appId={appId}
              env={env}
              canManage={canManage}
              promoting={activePromoteEnv === env.env_name}
              onTogglePromote={() =>
                setActivePromoteEnv((prev) => (prev === env.env_name ? null : env.env_name))
              }
              onPromoted={(msg) => {
                setActivePromoteEnv(null)
                setStatusMsg(msg)
                void load()
              }}
            />
          ))}
        </div>
      )}
    </section>
  )
}
