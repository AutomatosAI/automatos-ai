'use client'

/**
 * PRD-309 Wave 4 (D9) — Browser confirmation page for Automatos-brokered PKCE CLI sign-in.
 * Mirrors `/sign-in/phone`: validates loopback `127.0.0.1:<port>/callback`, shows which port on
 * this computer is requesting access, requires a freshly stepped-up Enterprise session, and
 * posts to `POST /api/v1/auth/cli/authorize` only after explicit Continue.
 */
import { Suspense, useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { apiBaseUrl } from '@/lib/api-base-url'
import { enterpriseWorkspaceHeaders, withSession } from '@/lib/enterprise/session-transport'

const CHALLENGE_RE = /^[A-Za-z0-9_-]{43}$/
const STATE_RE = /^[A-Za-z0-9._~-]{16,128}$/

interface ParsedCliRequest {
  readonly codeChallenge: string
  readonly codeChallengeMethod: 'S256'
  readonly redirectUri: string
  readonly port: number
  readonly state: string
}

function parseCliRequest(params: URLSearchParams | null): ParsedCliRequest | null {
  if (!params) return null
  const challenge = (params.get('code_challenge') ?? '').trim()
  const method = (params.get('code_challenge_method') ?? '').trim()
  const redirectUri = (params.get('redirect_uri') ?? '').trim()
  const state = (params.get('state') ?? '').trim()
  if (method !== 'S256' || !CHALLENGE_RE.test(challenge) || !STATE_RE.test(state)) return null
  let parsed: URL
  try {
    parsed = new URL(redirectUri)
  } catch {
    return null
  }
  const port = Number(parsed.port)
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1' || parsed.pathname !== '/callback') return null
  if (parsed.username || parsed.password) return null
  if (!Number.isInteger(port) || port < 1024 || port > 65535 || parsed.search || parsed.hash) return null
  return { codeChallenge: challenge, codeChallengeMethod: 'S256', redirectUri: `http://127.0.0.1:${port}/callback`, port, state }
}

function redirectToSignIn(stepUp: boolean) {
  const returnTo = `${window.location.pathname}${window.location.search}`
  const qs = new URLSearchParams({ return_to: returnTo })
  if (stepUp) qs.set('step_up', '1')
  window.location.assign(`${apiBaseUrl()}/api/v1/auth/oidc/start?${qs.toString()}`)
}

function CliSignInCard() {
  const params = useSearchParams()
  const req = parseCliRequest(params)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState<{ readonly text: string; readonly alert: boolean } | null>(null)

  const handleContinue = async () => {
    if (!req) return
    setBusy(true)
    setStatus(null)
    try {
      const resp = await fetch(
        `${apiBaseUrl()}/api/v1/auth/cli/authorize`,
        withSession({
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...enterpriseWorkspaceHeaders() },
          body: JSON.stringify({
            code_challenge: req.codeChallenge,
            code_challenge_method: req.codeChallengeMethod,
            redirect_uri: req.redirectUri,
            state: req.state,
          }),
        }),
      )
      if (resp.status === 401) {
        redirectToSignIn(false)
        return
      }
      if (resp.status === 403) {
        const body = await resp.json().catch(() => ({}))
        const code = (body as { code?: string; detail?: { code?: string } })?.code ?? (body as { detail?: { code?: string } })?.detail?.code
        if (code === 'step_up_required') {
          redirectToSignIn(true)
          return
        }
        setStatus({ text: 'You do not have permission to authorize CLI sign-in.', alert: true })
        return
      }
      if (!resp.ok) {
        setStatus({ text: 'Could not authorize CLI sign-in. Start again from your terminal.', alert: true })
        return
      }
      const data = (await resp.json()) as { redirect_url?: string }
      if (!data.redirect_url || !data.redirect_url.startsWith(`${req.redirectUri}?`)) {
        setStatus({ text: 'Unexpected callback response from server.', alert: true })
        return
      }
      setStatus({ text: 'Authorized. Returning to Automatos CLI…', alert: false })
      window.location.assign(data.redirect_url)
    } catch {
      setStatus({ text: 'Could not reach the Automatos server. Try again.', alert: true })
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-background p-6 text-foreground">
      <section aria-labelledby="cli-sign-in-title" className="w-full max-w-sm space-y-5 rounded-2xl border border-border bg-card p-6 text-card-foreground">
        <h1 id="cli-sign-in-title" className="text-xl font-semibold">Authorize Automatos CLI</h1>
        {!req ? (
          <p role="alert" className="text-sm text-destructive">
            This CLI sign-in link is missing required PKCE or loopback callback parameters. Run <code className="font-mono">automatos auth login --user</code> again.
          </p>
        ) : (
          <>
            <p className="text-sm">
              Authorize <strong className="font-medium">Automatos CLI</strong> listening on{' '}
              <code className="font-mono">127.0.0.1:{req.port}</code> on this computer.
            </p>
            <p className="text-sm font-medium">Continue only if you started this sign-in from your terminal.</p>
            {status && (
              <p role={status.alert ? 'alert' : 'status'} className={status.alert ? 'text-sm text-destructive' : 'text-sm'}>
                {status.text}
              </p>
            )}
            <div className="flex gap-3">
              <Button className="flex-1" disabled={busy} onClick={() => void handleContinue()}>
                {busy ? 'Authorizing…' : 'Continue'}
              </Button>
              <Button className="flex-1" variant="outline" disabled={busy} onClick={() => setStatus({ text: 'CLI sign-in cancelled. You may close this tab.', alert: false })}>
                Cancel
              </Button>
            </div>
          </>
        )}
      </section>
    </main>
  )
}

export function CliSignInConfirm() {
  return (
    <Suspense fallback={<main className="flex min-h-screen items-center justify-center bg-background p-6 text-sm text-muted-foreground">Loading…</main>}>
      <CliSignInCard />
    </Suspense>
  )
}
