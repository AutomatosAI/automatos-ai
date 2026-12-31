'use client'

/**
 * PRD-326 Wave 2B (US-206) — Single Private Cluster Agent row inside PDLC Studio.
 * Shows live heartbeat/status badge, key ID, namespace/secret allowlists, jobs view,
 * key rotation, and inline-confirmed revocation (no window.confirm).
 */
import { useRef, useState } from 'react'
import { KeyRound, ListChecks, ShieldOff } from 'lucide-react'

import { ErrorNote, type ErrorNoteText, LoadFailedNote, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import {
  listPdlcClusterJobs,
  revokePdlcCluster,
  rotatePdlcClusterKeys,
  type PdlcClusterAgentRecord,
  type PdlcClusterJobRecord,
} from '@/lib/api/pdlc-clusters'
import { errorText } from '@/lib/error-text'

function clusterStatusVariant(status: string): StatusVariant {
  if (status === 'online') return 'success'
  if (status === 'pending_registration') return 'info'
  if (status === 'degraded') return 'warning'
  if (status === 'revoked') return 'error'
  return 'neutral'
}

function jobStatusVariant(status: string): StatusVariant {
  if (status === 'succeeded' || status === 'completed') return 'success'
  if (status === 'failed' || status === 'rolled_back') return 'error'
  if (status === 'leased' || status === 'running') return 'info'
  return 'neutral'
}

function ClusterJobsDrawer({
  clusterId,
  jobs,
  loading,
  error,
  onRetry,
}: {
  readonly clusterId: string
  readonly jobs: readonly PdlcClusterJobRecord[]
  readonly loading: boolean
  readonly error: ErrorNoteText | null
  readonly onRetry: () => void
}) {
  return (
    <div
      data-testid={`cluster-jobs-${clusterId}`}
      className="rounded-lg border border-border bg-muted/20 p-3 space-y-2"
    >
      <p className="font-medium text-foreground">Recent cluster jobs</p>
      {error ? (
        <LoadFailedNote error={error} loading={loading} onRetry={onRetry} />
      ) : loading ? (
        <p className="text-muted-foreground">Loading jobs…</p>
      ) : jobs.length === 0 ? (
        <p className="text-muted-foreground">No jobs dispatched to this cluster yet.</p>
      ) : (
        <div className="divide-y divide-border rounded-md border border-border bg-card">
          {jobs.map((job) => (
            <div key={job.id} className="flex flex-wrap items-center justify-between gap-2 p-2">
              <div className="min-w-0 space-y-0.5">
                <p className="font-mono text-foreground">
                  {job.job_type} · ns {job.target_namespace}
                </p>
                <p className="font-mono text-[11px] text-muted-foreground">
                  job {job.id.slice(0, 8)} · key {job.key_id}
                  {job.completed_at ? ` · done ${job.completed_at}` : ''}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {job.envelope_purged && <StatusBadge size="sm" status="neutral">envelope purged</StatusBadge>}
                <StatusBadge size="sm" status={jobStatusVariant(job.status)}>{job.status}</StatusBadge>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function RevokeConfirmBanner({
  clusterId,
  clusterName,
  revoking,
  onCancel,
  onConfirm,
}: {
  readonly clusterId: string
  readonly clusterName: string
  readonly revoking: boolean
  readonly onCancel: () => void
  readonly onConfirm: () => void
}) {
  return (
    <div
      data-testid={`cluster-revoke-confirm-${clusterId}`}
      role="alert"
      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-destructive/40 bg-destructive/10 p-2.5"
    >
      <span className="text-foreground">
        Revoke <strong>{clusterName}</strong>? Polling credentials will be invalidated immediately.
      </span>
      <div className="flex items-center gap-1.5">
        <Button type="button" size="sm" variant="ghost" disabled={revoking} onClick={onCancel}>
          Cancel
        </Button>
        <Button type="button" size="sm" variant="destructive" disabled={revoking} onClick={onConfirm}>
          {revoking ? 'Revoking…' : 'Confirm Revoke'}
        </Button>
      </div>
    </div>
  )
}

export interface PdlcClusterRowProps {
  readonly cluster: PdlcClusterAgentRecord
  readonly canManage: boolean
  readonly onUpdated: (cluster: PdlcClusterAgentRecord, statusMsg: string) => void
}

export function PdlcClusterRow({ cluster, canManage, onUpdated }: PdlcClusterRowProps) {
  const [jobsOpen, setJobsOpen] = useState(false)
  const [jobsLoading, setJobsLoading] = useState(false)
  const [jobs, setJobs] = useState<readonly PdlcClusterJobRecord[]>([])
  const [rotating, setRotating] = useState(false)
  const [confirmingRevoke, setConfirmingRevoke] = useState(false)
  const [revoking, setRevoking] = useState(false)
  const [jobsError, setJobsError] = useState<ErrorNoteText | null>(null)
  const [rowError, setRowError] = useState<ErrorNoteText | null>(null)

  const jobsAskRef = useRef(0)

  const loadJobs = async () => {
    const ask = ++jobsAskRef.current
    setJobsLoading(true)
    try {
      const res = await listPdlcClusterJobs(cluster.id)
      if (ask !== jobsAskRef.current) return
      setJobs(Array.isArray(res.jobs) ? res.jobs : [])
      setJobsError(null)
    } catch (err) {
      if (ask === jobsAskRef.current) setJobsError(errorText(err, 'Could not load cluster jobs.'))
    } finally {
      if (ask === jobsAskRef.current) setJobsLoading(false)
    }
  }

  const toggleJobs = () => {
    setRowError(null)
    setJobsOpen(!jobsOpen)
    if (!jobsOpen) void loadJobs()
  }

  const handleRotateKeys = async () => {
    setRowError(null)
    setRotating(true)
    try {
      const res = await rotatePdlcClusterKeys(cluster.id)
      const msg = res.rotation_requested
        ? `Key rotation requested for ${cluster.name} (active key_id ${res.key_id}); agent will rotate on next poll.`
        : `Rotated keys for ${cluster.name} (key_id ${res.key_id}).`
      onUpdated(res.cluster, msg)
    } catch (err) {
      setRowError(errorText(err, 'Could not rotate cluster keys.'))
    } finally {
      setRotating(false)
    }
  }

  const handleConfirmRevoke = async () => {
    setRowError(null)
    setRevoking(true)
    try {
      const res = await revokePdlcCluster(cluster.id)
      setConfirmingRevoke(false)
      onUpdated(res.cluster, `Revoked cluster agent ${cluster.name}.`)
    } catch (err) {
      setRowError(errorText(err, 'Could not revoke cluster agent.'))
    } finally {
      setRevoking(false)
    }
  }

  const isRevoked = cluster.status === 'revoked'

  return (
    <article
      data-testid={`cluster-row-${cluster.id}`}
      aria-label={`Cluster ${cluster.name}`}
      className="rounded-xl border border-border bg-card p-4 space-y-3 text-xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-foreground">{cluster.name}</h3>
            <StatusBadge status={clusterStatusVariant(cluster.status)} dot={cluster.status === 'online'}>
              {cluster.status.replace(/_/g, ' ')}
            </StatusBadge>
            <span className="font-mono text-muted-foreground">{cluster.cluster_slug}</span>
          </div>
          <p className="font-mono text-muted-foreground">
            key_id {cluster.key_id}
            {cluster.agent_version ? ` · v${cluster.agent_version}` : ''}
            {' · '}
            {cluster.last_heartbeat_at ? `heartbeat ${cluster.last_heartbeat_at}` : 'no heartbeat yet'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button type="button" size="sm" variant="outline" onClick={() => void toggleJobs()}>
            <ListChecks className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
            {jobsOpen ? 'Hide Jobs' : 'View Jobs'}
          </Button>
          {canManage && !isRevoked && (
            <>
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={rotating || revoking}
                onClick={() => void handleRotateKeys()}
              >
                <KeyRound className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
                {rotating ? 'Rotating…' : 'Rotate Keys'}
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={rotating || revoking}
                onClick={() => setConfirmingRevoke((cur) => !cur)}
              >
                <ShieldOff className="h-3.5 w-3.5 mr-1" aria-hidden="true" />
                Revoke
              </Button>
            </>
          )}
        </div>
      </div>

      <div className="grid gap-2 border-t border-border pt-2.5 sm:grid-cols-2">
        <div>
          <span className="text-muted-foreground">Allowed namespaces: </span>
          <span className="font-mono text-foreground">
            {cluster.allowed_namespaces.length > 0 ? cluster.allowed_namespaces.join(', ') : 'none'}
          </span>
        </div>
        <div>
          <span className="text-muted-foreground">Managed secrets: </span>
          <span className="font-mono text-foreground">
            {cluster.managed_secret_names.length > 0 ? cluster.managed_secret_names.join(', ') : 'none'}
          </span>
        </div>
      </div>

      {confirmingRevoke && !isRevoked && (
        <RevokeConfirmBanner
          clusterId={cluster.id}
          clusterName={cluster.name}
          revoking={revoking}
          onCancel={() => setConfirmingRevoke(false)}
          onConfirm={() => void handleConfirmRevoke()}
        />
      )}

      <ErrorNote error={rowError} />
      {jobsOpen && <ClusterJobsDrawer clusterId={cluster.id} jobs={jobs} loading={jobsLoading} error={jobsError} onRetry={() => void loadJobs()} />}
    </article>
  )
}
