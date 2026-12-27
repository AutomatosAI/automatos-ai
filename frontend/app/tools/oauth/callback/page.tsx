'use client'

/**
 * PRD-322 Wave 2 (US-202) — OAuth 2.0 PKCE browser callback page (`/tools/oauth/callback`).
 *
 * Reads `code` and `state` from the URL query string, matches `state` against the tab-scoped
 * `sessionStorage` entry written on start (immediately clearing it), posts to
 * `POST /api/connectors/oauth/callback` under step-up auth, and renders a safe status card
 * without ever exposing raw OAuth tokens.
 */
import Link from 'next/link'
import { useSearchParams } from 'next/navigation'
import { Suspense, useEffect, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2 } from 'lucide-react'
import { OAUTH_PENDING_PREFIX } from '@/components/onboarding/firebase-oauth-section'
import { stepUpRefusalOf } from '@/components/shared/credentials/use-credential-requests'
import { Button } from '@/components/ui/button'
import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'

interface OAuthCallbackResponse {
  readonly connected: boolean
  readonly provider?: string
  readonly expires_at?: string
}

async function postOAuthCallback(payload: {
  credential_id: number
  code: string
  state: string
}): Promise<OAuthCallbackResponse> {
  return apiClient.request<OAuthCallbackResponse>('/api/connectors/oauth/callback', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

function readPendingCredentialId(state: string): number | null {
  if (typeof window === 'undefined') return null
  const raw = window.sessionStorage.getItem(`${OAUTH_PENDING_PREFIX}${state}`)
  if (!raw) return null
  try {
    const parsed = JSON.parse(raw) as { credentialId?: unknown }
    return typeof parsed.credentialId === 'number' && parsed.credentialId >= 0 ? parsed.credentialId : null
  } catch {
    return null
  }
}

function clearPendingCredentialId(state: string): void {
  if (typeof window !== 'undefined') {
    window.sessionStorage.removeItem(`${OAUTH_PENDING_PREFIX}${state}`)
  }
}

function OAuthCallbackInner() {
  const searchParams = useSearchParams()
  const [phase, setPhase] = useState<'working' | 'done' | 'error'>('working')
  const [message, setMessage] = useState<string>('Completing OAuth authorization…')
  const startedRef = useRef(false)
  const submitCallback = useStepUp(postOAuthCallback)

  useEffect(() => {
    if (startedRef.current) return
    startedRef.current = true
    const oauthErr = searchParams?.get('error')
    if (oauthErr) {
      setPhase('error')
      setMessage('Authorization was cancelled or denied by the provider. Return to Tools & Integrations to try again.')
      return
    }
    const code = (searchParams?.get('code') || '').trim()
    const state = (searchParams?.get('state') || '').trim()
    if (!code || !state) {
      setPhase('error')
      setMessage('Missing authorization code or state parameter. Start the connection flow again from Tools & Integrations.')
      return
    }
    const credentialId = readPendingCredentialId(state)
    if (credentialId === null) {
      setPhase('error')
      setMessage('Could not match this OAuth callback to an active browser session. Start the sign-in flow again.')
      return
    }
    submitCallback({ credential_id: credentialId, code, state })
      .then((res) => {
        clearPendingCredentialId(state)
        setPhase('done')
        setMessage(
          res.connected
            ? 'Connection authorized and saved to your encrypted workspace vault.'
            : 'Connection completed.',
        )
      })
      .catch((err) => {
        clearPendingCredentialId(state)
        const mapped = stepUpRefusalOf(err)
        setPhase('error')
        setMessage(mapped instanceof Error ? mapped.message : 'Failed to complete OAuth authorization.')
      })
  }, [searchParams, submitCallback])

  return (
    <main className="mx-auto flex min-h-[60vh] max-w-md flex-col items-center justify-center p-6">
      <div
        data-testid="oauth-callback-card"
        data-phase={phase}
        className="w-full rounded-xl border border-border bg-card p-6 space-y-4 text-center"
      >
        {phase === 'working' && (
          <div className="flex flex-col items-center gap-2">
            <Loader2 className="h-6 w-6 animate-spin text-primary" aria-hidden="true" />
            <h1 className="text-base font-semibold text-foreground">Connecting…</h1>
          </div>
        )}
        {phase === 'done' && (
          <div className="flex flex-col items-center gap-2">
            <CheckCircle2 className="h-6 w-6 text-success" aria-hidden="true" />
            <h1 className="text-base font-semibold text-foreground">Connected</h1>
          </div>
        )}
        {phase === 'error' && (
          <div className="flex flex-col items-center gap-2">
            <AlertCircle className="h-6 w-6 text-destructive" aria-hidden="true" />
            <h1 className="text-base font-semibold text-foreground">Authorization did not complete</h1>
          </div>
        )}
        <p data-testid="oauth-callback-message" className="text-xs text-muted-foreground">
          {message}
        </p>
        <Button asChild size="sm" variant={phase === 'done' ? 'default' : 'outline'}>
          <Link href="/tools">Return to Tools &amp; Integrations</Link>
        </Button>
      </div>
    </main>
  )
}

export default function OAuthCallbackPage() {
  return (
    <Suspense
      fallback={
        <main className="mx-auto flex min-h-[60vh] max-w-md items-center justify-center p-6 text-xs text-muted-foreground">
          Loading callback…
        </main>
      }
    >
      <OAuthCallbackInner />
    </Suspense>
  )
}
