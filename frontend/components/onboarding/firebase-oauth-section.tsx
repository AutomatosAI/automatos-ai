'use client'

/**
 * PRD-322 Wave 2 (US-202) — Optional Google OAuth 2.0 PKCE sign-in block for Firebase Hosting.
 *
 * Queries `GET /api/connectors/oauth/firebase/status`; hides completely when the server has not
 * configured `GOOGLE_FIREBASE_OAUTH_CLIENT_ID/SECRET`, falling back cleanly to Service Account JSON.
 * Stores `{ credentialId, slotName }` in tab-scoped `sessionStorage` keyed by the single-use CSRF
 * `state` token so `/tools/oauth/callback` can complete the exchange with zero secrets in the URL.
 */
import { useEffect, useState } from 'react'
import { AlertTriangle, ExternalLink, Loader2 } from 'lucide-react'
import { stepUpRefusalOf } from '@/components/shared/credentials/use-credential-requests'
import { Button } from '@/components/ui/button'
import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'

export const OAUTH_PENDING_PREFIX = 'automatos_oauth_pkce:'

interface FirebaseOAuthStatus {
  readonly oauth_enabled: boolean
  readonly scope_warning?: string
}

interface FirebaseOAuthStartResponse {
  readonly authorize_url: string
  readonly state: string
  readonly expires_in: number
  readonly credential_id: number
  readonly scope_warning?: string
}

export interface FirebaseOAuthSectionProps {
  readonly projectId: string
  readonly siteId: string
  readonly slotName?: string | null
  readonly onNavigate?: (url: string) => void
}

async function startFirebaseOAuth(payload: Record<string, unknown>): Promise<FirebaseOAuthStartResponse> {
  return apiClient.request<FirebaseOAuthStartResponse>('/api/connectors/oauth/firebase/start', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

function isGoogleAuthorizeUrl(url: string): boolean {
  try {
    const parsed = new URL(url)
    return parsed.protocol === 'https:' && parsed.hostname === 'accounts.google.com'
  } catch {
    return false
  }
}

export function FirebaseOAuthSection({
  projectId,
  siteId,
  slotName,
  onNavigate,
}: FirebaseOAuthSectionProps) {
  const [status, setStatus] = useState<FirebaseOAuthStatus | null>(null)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const startWithStepUp = useStepUp(startFirebaseOAuth)

  useEffect(() => {
    let active = true
    apiClient
      .get<FirebaseOAuthStatus>('/api/connectors/oauth/firebase/status')
      .then((res) => {
        if (active && res && typeof res === 'object' && res.oauth_enabled === true) {
          setStatus(res)
        }
      })
      .catch(() => {
        // Unconfigured or unmocked in isolated tests: stay hidden cleanly.
      })
    return () => {
      active = false
    }
  }, [])

  if (!status?.oauth_enabled) return null

  const handleOAuthStart = async () => {
    const trimmedProject = projectId.trim()
    if (!trimmedProject) {
      setError('Enter your Firebase Project ID above before signing in with Google.')
      return
    }
    setStarting(true)
    setError(null)
    try {
      const redirectUri = `${window.location.origin}/tools/oauth/callback`
      const res = await startWithStepUp({
        project_id: trimmedProject,
        site_id: siteId.trim() || undefined,
        redirect_uri: redirectUri,
        slot_name: slotName || undefined,
      })
      if (!isGoogleAuthorizeUrl(res.authorize_url)) {
        throw new Error('Server returned an unexpected Google authorization URL.')
      }
      window.sessionStorage.setItem(
        `${OAUTH_PENDING_PREFIX}${res.state}`,
        JSON.stringify({ credentialId: res.credential_id, projectId: trimmedProject }),
      )
      if (onNavigate) {
        onNavigate(res.authorize_url)
      } else {
        window.location.assign(res.authorize_url)
      }
    } catch (err) {
      const mapped = stepUpRefusalOf(err)
      setError(mapped instanceof Error ? mapped.message : 'Could not start Google OAuth sign-in.')
    } finally {
      setStarting(false)
    }
  }

  return (
    <div
      data-testid="firebase-oauth-section"
      className="rounded-lg border border-border bg-muted/30 p-3 space-y-2"
    >
      <div className="flex items-start gap-2 text-[11px] text-muted-foreground">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500" aria-hidden="true" />
        <span>
          {status.scope_warning ||
            'Google OAuth grants account-wide Firebase Hosting access. Use a project-scoped Service Account JSON below for single-project isolation.'}
        </span>
      </div>
      {error && (
        <p role="alert" data-testid="firebase-oauth-error" className="text-xs text-destructive">
          {error}
        </p>
      )}
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={starting}
        onClick={handleOAuthStart}
        data-testid="firebase-oauth-start-btn"
        className="w-full"
      >
        {starting ? (
          <>
            <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            Redirecting to Google…
          </>
        ) : (
          <>
            <ExternalLink className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
            Sign in with Google (OAuth)
          </>
        )}
      </Button>
    </div>
  )
}
