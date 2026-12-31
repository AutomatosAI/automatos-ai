'use client'

import { useEffect, useRef, useState } from 'react'

import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { verifyPdlcAppReleasable, verifyPdlcAppTraceable, type PdlcApp } from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'
import { SaidLine } from './front/front-parts'

const MAX_POLLS = 120
const DEFAULT_POLL_MS = 2000

function waitWithRef(ms: number, timerRef: { current: ReturnType<typeof setTimeout> | null }): Promise<void> {
  return new Promise((resolve) => {
    timerRef.current = setTimeout(() => {
      timerRef.current = null
      resolve()
    }, ms)
  })
}

/** Moves an app up a level: "Verify traceable" (runbook and alert rules) and "Verify releasable" (signed releases). */
export function PdlcAppLevelControls({
  app,
  canManage,
  pollMs = DEFAULT_POLL_MS,
  onVerified,
}: {
  app: PdlcApp
  canManage: boolean
  pollMs?: number
  onVerified: () => void
}) {
  const [verifyingTraceable, setVerifyingTraceable] = useState(false)
  const [verifyingReleasable, setVerifyingReleasable] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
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
      for (let attempt = 0; attempt < MAX_POLLS; attempt += 1) {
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
        setErrorMsg(errorText(err, 'Traceable verification failed.'))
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
        setErrorMsg(errorText(err, 'Releasable verification failed.'))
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
      <SaidLine className="text-muted-foreground">{errorMsg ? null : statusMsg}</SaidLine>
      <ErrorNote error={errorMsg} />
    </div>
  )
}
