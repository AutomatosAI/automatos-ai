'use client'

import { useCallback, useEffect, useState, type ReactNode } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import { getPdlcStatus, type PdlcModuleStatus } from '@/lib/api/pdlc'

export interface PdlcGateProps {
  children: ReactNode | ((status: PdlcModuleStatus) => ReactNode)
}

/**
 * PRD-321 §5 & Rule 12 — Core PDLC pages show only while the PDLC module or capability
 * is enabled for this workspace; otherwise they explain plainly what is missing.
 */
export function PdlcGate({ children }: PdlcGateProps) {
  const [status, setStatus] = useState<PdlcModuleStatus | null>(null)
  const [error, setError] = useState<unknown>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      setStatus(await getPdlcStatus())
    } catch (err) {
      setError(err)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  if (loading && !status) {
    return <LoadingState variant="page" label="Checking PDLC module status" />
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
          {status.reason || 'Enable the PDLC module or coding sandboxes to connect apps and prove pull requests.'}
        </p>
      </section>
    )
  }

  return <>{typeof children === 'function' ? children(status) : children}</>
}
