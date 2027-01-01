'use client'

import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { getPdlcStatus, type PdlcModuleStatus } from '@/lib/api/pdlc'

export interface PdlcGateProps {
  children: ReactNode | ((status: PdlcModuleStatus) => ReactNode)
}

/**
 * PRD-321 §5 & Rule 12 — Core PDLC pages show only while the PDLC module or capability
 * is enabled for the active workspace; switching workspaces refetches status and remounts
 * the gated subtree while discarding stale responses from the previous workspace.
 *
 * It waits until the workspace is known: a page that is drawn before that is drawn a second time when it is, and has then
 * already followed and dropped what was in its address.
 */
export function PdlcGate({ children }: PdlcGateProps) {
  const wsCtx = useWorkspaceOptional()
  const workspaceId = wsCtx?.workspace?.id ?? null
  const waiting = workspaceId === null && Boolean(wsCtx?.isLoading)
  const [status, setStatus] = useState<PdlcModuleStatus | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [loading, setLoading] = useState(true)
  const requestGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++requestGenRef.current
    setLoading(true)
    setError(null)
    try {
      const next = await getPdlcStatus()
      if (gen !== requestGenRef.current) return
      setStatus(next)
    } catch (err) {
      if (gen !== requestGenRef.current) return
      setError(err)
    } finally {
      if (gen === requestGenRef.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    setStatus(null)
    setError(null)
    if (!waiting) void load()
  }, [workspaceId, waiting, load])

  if (waiting || (loading && !status)) {
    return <LoadingState variant="page" label="Loading" />
  }
  if (!status) {
    return <ErrorState error={error} onRetry={() => void load()} />
  }
  if (!status.enabled) {
    return (
      <section
        aria-label="PDLC unavailable"
        className="mx-auto max-w-2xl rounded-xl border border-border bg-card p-6 text-card-foreground"
      >
        <h2 className="text-lg font-semibold">PDLC is not enabled for this workspace</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          {status.reason || 'An owner or admin can switch it on. Then you can check changes before they go live, and release them safely.'}
        </p>
      </section>
    )
  }

  return (
    <div key={workspaceId ?? 'default'}>
      {typeof children === 'function' ? children(status) : children}
    </div>
  )
}
