'use client'

/**
 * PRD-326 Wave 1 (US-104) — PDLC Environments Panel.
 * Displays ordered `dev` / `stg` / `prod` environment cards with guardrail mode badges
 * (`sandbox` / `allowlist` / `live`), deploy bridge badge, "Apply 3-Stage Preset" action,
 * and inline Promote form backed by `/api/v1/pdlc/apps/{app_id}/environments*`.
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Layers, Rocket, ShieldCheck } from 'lucide-react'

import { ErrorNote, type ErrorNoteText, LoadFailedNote, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  applyPdlcEnvPreset,
  getPdlcAppEnvironments,
  type PdlcAppEnvironment,
  type PdlcAppEnvironmentsResponse,
  type PdlcGuardrailMode,
} from '@/lib/api/pdlc-environments'
import { errorText, reloadErrorText } from '@/lib/error-text'
import { PdlcPromoteForm, type PdlcPromoteFormProps } from './pdlc-promote-form'

const GUARDRAIL_BADGE: Record<PdlcGuardrailMode, { label: string; status: StatusVariant }> = {
  sandbox: { label: 'sandbox', status: 'info' },
  allowlist: { label: 'allowlist', status: 'warning' },
  live: { label: 'live', status: 'success' },
}

function shortDigest(digest: string | null | undefined): string {
  if (!digest) return 'not deployed'
  return digest.length > 22 ? `${digest.slice(0, 19)}…` : digest
}

const ASK_TO_PROMOTE = 'Ask an owner or admin of this workspace to promote.'

/** The server says who may ask or promote. Without its word, whoever manages the apps may. */
function mayPromote({ promotion_offer }: PdlcAppEnvironment, canManage: boolean): boolean {
  return promotion_offer ? promotion_offer.viewer.may_ask || promotion_offer.viewer.may_promote : canManage
}

/** Who can promote, for somebody who cannot: each reason once, not once for each environment. */
function whoCanPromote(envs: readonly PdlcAppEnvironment[], canManage: boolean): readonly string[] {
  const barred = envs.filter((env) => !mayPromote(env, canManage))
  return [...new Set(barred.map((env) => env.promotion_offer?.viewer.reason ?? ASK_TO_PROMOTE))]
}

function EnvironmentStageCard({
  allowed,
  promoting,
  onTogglePromote,
  ...form
}: Omit<PdlcPromoteFormProps, 'onCancel'> & {
  readonly allowed: boolean
  readonly promoting: boolean
  readonly onTogglePromote: () => void
}) {
  const { env } = form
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
      {allowed && !promoting && (
        <Button type="button" size="sm" variant="outline" className="w-full gap-1.5" onClick={onTogglePromote}>
          <Rocket className="h-3.5 w-3.5" />
          Promote
        </Button>
      )}
      {allowed && promoting && <PdlcPromoteForm {...form} onCancel={onTogglePromote} />}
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
  const [statusMsg, setStatusMsg] = useState<ReactNode>(null)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
  const [loadError, setLoadError] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)
  const hasDataRef = useRef(Boolean(initialData))

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    const sayFailed = (err: unknown) =>
      setLoadError(hasDataRef.current ? reloadErrorText(err) : errorText(err, `Could not load the environments for ${appName}.`))
    try {
      const res = await getPdlcAppEnvironments(appId)
      if (gen !== reqGenRef.current) return
      if (!Array.isArray(res?.environments)) return sayFailed(null)
      hasDataRef.current = true
      setData(res)
      setLoadError(null)
    } catch (err) {
      if (gen === reqGenRef.current) sayFailed(err)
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
      hasDataRef.current = true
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

      {statusMsg && <p role="status" data-testid="environments-said" className="text-xs text-foreground">{statusMsg}</p>}
      <ErrorNote error={errorMsg} />
      {!(data && activePromoteEnv) && <LoadFailedNote error={loadError} loading={loading} onRetry={() => void load()} />}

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
              appName={appName}
              env={env}
              allowed={mayPromote(env, canManage)}
              promoting={activePromoteEnv === env.env_name}
              checking={loading}
              loadError={loadError}
              onTogglePromote={() => {
                const opens = activePromoteEnv !== env.env_name
                setActivePromoteEnv(opens ? env.env_name : null)
                if (opens) void load() // the page may have been open for hours: the newest build and approval
              }}
              onPromoted={(msg) => {
                setActivePromoteEnv(null)
                setStatusMsg(msg)
                void load()
              }}
              onAsked={async (msg) => {
                setStatusMsg(msg)
                await load()
              }}
              onCheckAgain={load}
            />
          ))}
        </div>
      )}
      {whoCanPromote(envs, canManage).map((reason) => (
        <p key={reason} data-testid="who-can-promote" className="text-xs text-muted-foreground">{reason}</p>
      ))}
    </section>
  )
}
