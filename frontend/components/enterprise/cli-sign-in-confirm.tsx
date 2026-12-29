'use client'

/**
 * PRD-309 Wave 4 (D9) — Browser confirmation page for Automatos-brokered PKCE CLI sign-in.
 * Mirrors `/sign-in/phone`: validates loopback `127.0.0.1:<port>/callback`, shows which port on
 * this computer is requesting access, requires a freshly stepped-up Enterprise session, and
 * posts to `POST /api/v1/auth/cli/authorize` only after explicit Continue.
 */
import { Suspense, useRef, useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { apiBaseUrl } from '@/lib/api-base-url'
import { enterpriseWorkspaceHeaders, withSession } from '@/lib/enterprise/session-transport'

const CHALLENGE_RE = /^[A-Za-z0-9_-]{43}$/
const STATE_RE = /^[A-Za-z0-9._~-]{16,128}$/

const CLI_CANCELLED_MESSAGE = 'CLI sign-in cancelled. You may close this tab.'
const REDIRECT_SIGN_IN_MESSAGE = 'Redirecting to sign in…'
const REDIRECT_STEP_UP_MESSAGE = 'Redirecting to confirm your identity…'
const REDIRECT_CALLBACK_MESSAGE = 'Authorized. Returning to Automatos CLI…'

interface ParsedCliRequest {
  readonly codeChallenge: string
  readonly codeChallengeMethod: 'S256'
  readonly redirectUri: string
  readonly port: number
  readonly state: string
}

type CliSignInState =
  | { readonly kind: 'waiting'; readonly error: string | null }
  | { readonly kind: 'submitting' }
  | { readonly kind: 'redirecting'; readonly message: string }
  | { readonly kind: 'cancelled'; readonly message: string }

const INITIAL_STATE: CliSignInState = { kind: 'waiting', error: null }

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

async function resolveAuthorizeOutcome(
  resp: Response,
  redirectUri: string,
): Promise<{ readonly next: CliSignInState; readonly redirect?: () => void }> {
  if (resp.status === 401) {
    return { next: { kind: 'redirecting', message: REDIRECT_SIGN_IN_MESSAGE }, redirect: () => redirectToSignIn(false) }
  }
  if (resp.status === 403) {
    const body = (await resp.json().catch(() => ({}))) as { code?: string; detail?: { code?: string } }
    const code = body?.code ?? body?.detail?.code
    if (code === 'step_up_required') {
      return { next: { kind: 'redirecting', message: REDIRECT_STEP_UP_MESSAGE }, redirect: () => redirectToSignIn(true) }
    }
    return { next: { kind: 'waiting', error: 'You do not have permission to authorize CLI sign-in.' } }
  }
  if (!resp.ok) {
    return { next: { kind: 'waiting', error: 'Could not authorize CLI sign-in. Start again from your terminal.' } }
  }
  const data = (await resp.json().catch(() => null)) as { redirect_url?: string } | null
  const redirectUrl = data?.redirect_url
  if (!redirectUrl || !redirectUrl.startsWith(`${redirectUri}?`)) {
    return { next: { kind: 'waiting', error: 'Unexpected callback response from server.' } }
  }
  return { next: { kind: 'redirecting', message: REDIRECT_CALLBACK_MESSAGE }, redirect: () => window.location.assign(redirectUrl) }
}

function continueButtonLabel(kind: Exclude<CliSignInState['kind'], 'cancelled'>): string {
  if (kind === 'submitting') return 'Authorizing…'
  if (kind === 'redirecting') return 'Redirecting…'
  return 'Continue'
}

function CliSignInCard() {
  const params = useSearchParams()
  const req = parseCliRequest(params)
  const [state, setState] = useState<CliSignInState>(INITIAL_STATE)
  const phaseRef = useRef<CliSignInState['kind']>(INITIAL_STATE.kind)

  const transition = (next: CliSignInState) => {
    phaseRef.current = next.kind
    setState(next)
  }

  const handleContinue = async () => {
    if (!req || phaseRef.current !== 'waiting') return
    transition({ kind: 'submitting' })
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
      const outcome = await resolveAuthorizeOutcome(resp, req.redirectUri)
      transition(outcome.next)
      outcome.redirect?.()
    } catch {
      transition({ kind: 'waiting', error: 'Could not reach the Automatos server. Try again.' })
    }
  }

  const handleCancel = () => {
    if (!req || phaseRef.current !== 'waiting') return
    transition({ kind: 'cancelled', message: CLI_CANCELLED_MESSAGE })
  }

  const isBusy = state.kind === 'submitting' || state.kind === 'redirecting'

  return (
    <main className="flex min-h-screen items-center justify-center bg-background p-6 text-foreground">
      <section aria-labelledby="cli-sign-in-title" className="w-full max-w-sm space-y-5 rounded-2xl border border-border bg-card p-6 text-card-foreground">
        <h1 id="cli-sign-in-title" className="text-xl font-semibold">Authorize Automatos CLI</h1>
        {!req ? (
          <p role="alert" className="text-sm text-destructive">
            This CLI sign-in link is missing required PKCE or loopback callback parameters. Run <code className="font-mono">automatos auth login --user</code> again.
          </p>
        ) : state.kind === 'cancelled' ? (
          <p role="status" className="text-sm">{state.message}</p>
        ) : (
          <>
            <p className="text-sm">
              Authorize <strong className="font-medium">Automatos CLI</strong> listening on{' '}
              <code className="font-mono">127.0.0.1:{req.port}</code> on this computer.
            </p>
            <p className="text-sm font-medium">Continue only if you started this sign-in from your terminal.</p>
            {state.kind === 'waiting' && state.error && (
              <p role="alert" className="text-sm text-destructive">{state.error}</p>
            )}
            {state.kind === 'redirecting' && (
              <p role="status" className="text-sm">{state.message}</p>
            )}
            <div className="flex gap-3">
              <Button type="button" className="flex-1" disabled={isBusy} onClick={() => void handleContinue()}>
                {continueButtonLabel(state.kind)}
              </Button>
              <Button type="button" className="flex-1" variant="outline" disabled={isBusy} onClick={handleCancel}>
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
