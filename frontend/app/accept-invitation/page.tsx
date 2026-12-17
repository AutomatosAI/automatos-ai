'use client'

import { useEffect, useState, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { useAuth, useUser, SignIn, SignUp } from '@clerk/nextjs'
import { useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import { apiBaseUrl } from '@/lib/api-base-url'
import { forgetMenus } from '@/lib/menu/forget'
import { resetNonQueryWorkspaceStores } from '@/components/workspace-provider'
import { ArrowLeft, CheckCircle2, AlertCircle, Loader2, Mail, RotateCcw } from 'lucide-react'
import Link from 'next/link'
import { SaasOnlyNotice } from '@/components/local/saas-only-notice'
import { isRouteAvailableInEdition } from '@/lib/auth-edition'

interface InvitationInfo {
    email: string
    role: string
    workspace_name: string
    inviter_name: string | null
    expires_at: string
    expired: boolean
    accepted: boolean
}

interface AcceptResponse {
    workspace_id: string
    workspace_name: string
    role: string
    already_member: boolean
}

function clearAccountSessionBeforeSignOut(queryClient: ReturnType<typeof useQueryClient>): string | null {
    let previousWorkspace: string | null = null
    try {
        previousWorkspace = localStorage.getItem('last_active_workspace')
        localStorage.removeItem('last_active_workspace')
        localStorage.removeItem('last_active_org')
    } catch {
        // Ignore blocked storage environments.
    }
    resetNonQueryWorkspaceStores()
    forgetMenus(queryClient)
    queryClient.clear()
    return previousWorkspace
}

async function switchAccountOnInvite(
    queryClient: ReturnType<typeof useQueryClient>,
    signOut: (opts: { redirectUrl: string }) => Promise<void>,
    redirectBack: string,
): Promise<void> {
    const prevWs = clearAccountSessionBeforeSignOut(queryClient)
    try {
        await signOut({ redirectUrl: redirectBack })
    } catch (err) {
        if (prevWs) {
            try {
                localStorage.setItem('last_active_workspace', prevWs)
            } catch {
                // Ignore blocked storage environments.
            }
        }
        throw err
    }
}

function AcceptInvitationInner() {
    const router = useRouter()
    const searchParams = useSearchParams()
    const token = searchParams.get('token')

    const { isLoaded: authLoaded, isSignedIn, signOut } = useAuth()
    const { user } = useUser()
    const queryClient = useQueryClient()

    const [info, setInfo] = useState<InvitationInfo | null>(null)
    const [infoError, setInfoError] = useState<string | null>(null)
    const [accepting, setAccepting] = useState(false)
    const [accepted, setAccepted] = useState<AcceptResponse | null>(null)
    const [acceptError, setAcceptError] = useState<string | null>(null)

    // Look up the invitation metadata (public, no auth) so we can show
    // workspace name + inviter even before sign-in.
    useEffect(() => {
        if (!token) {
            setInfoError('No invitation token provided in the link.')
            return
        }
        const baseUrl = apiBaseUrl()
        fetch(`${baseUrl}/api/team/invitation-info?token=${encodeURIComponent(token)}`)
            .then(async (r) => {
                if (!r.ok) {
                    const body = await r.json().catch(() => ({}))
                    throw new Error(body.detail || `HTTP ${r.status}`)
                }
                return r.json()
            })
            .then(setInfo)
            .catch((e: Error) => setInfoError(e.message || 'Could not load invitation'))
    }, [token])

    // Clear any prior account's accept error when signing out (Clerk SPA
    // signOut keeps AcceptInvitationInner mounted on the same route).
    useEffect(() => {
        if (!isSignedIn) {
            setAcceptError(null)
        }
    }, [isSignedIn])

    // Once Clerk is loaded and the user is signed in, exchange the token.
    // CRITICAL: acceptError MUST gate this effect — without it, a server
    // failure causes an infinite POST loop (setAccepting(false) re-fires
    // the effect, which retries, which fails, which re-fires…).
    useEffect(() => {
        if (!authLoaded || !isSignedIn || !token) return
        if (accepted || accepting || acceptError) return
        if (!info || info.expired || info.accepted) return

        setAccepting(true)
        setAcceptError(null)

        apiClient
            .request<AcceptResponse>('/api/team/accept-invitation', {
                method: 'POST',
                body: { token },
            })
            .then((res) => {
                setAccepted(res)
                if (typeof window !== 'undefined') {
                    try {
                        localStorage.setItem('last_active_workspace', res.workspace_id)
                    } catch {
                        // Ignore blocked storage environments.
                    }
                }
                setTimeout(() => router.push('/chat'), 1500)
            })
            .catch((e: Error) => {
                setAcceptError(e.message || 'Failed to accept invitation')
            })
            .finally(() => setAccepting(false))
    }, [authLoaded, isSignedIn, token, info, accepted, accepting, acceptError, router])

    if (!token) {
        return <ErrorState title="Invalid link" detail="This invitation link is missing a token." />
    }

    if (infoError) {
        return <ErrorState title="Invitation not found" detail={infoError} />
    }

    if (!info || !authLoaded) {
        return (
            <Shell>
                <div className="flex flex-col items-center text-center gap-4">
                    <Loader2 className="w-8 h-8 animate-spin text-[hsl(var(--info))]" />
                    <p className="text-muted-foreground">Loading invitation…</p>
                </div>
            </Shell>
        )
    }

    if (info.expired) {
        return <ErrorState title="Invitation expired" detail="This invitation is past its expiration date. Ask the workspace admin to send a new one." />
    }

    if (info.accepted && !accepted) {
        return <ErrorState title="Already accepted" detail="This invitation has already been used. Sign in to access the workspace." cta={{ href: '/sign-in', label: 'Go to sign-in' }} />
    }

    if (accepted) {
        return (
            <Shell>
                <div className="flex flex-col items-center text-center gap-4">
                    <CheckCircle2 className="w-12 h-12 text-success" />
                    <h1 className="text-2xl font-semibold">You&apos;re in!</h1>
                    <p className="text-muted-foreground">
                        Joined <span className="text-foreground font-medium">{accepted.workspace_name}</span> as{' '}
                        <span className="text-foreground font-medium">{accepted.role}</span>.
                    </p>
                    <p className="text-sm text-muted-foreground">Redirecting to chat…</p>
                </div>
            </Shell>
        )
    }

    if (!isSignedIn) {
        return <SignUpInvitationState info={info} token={token} />
    }

    // Signed in but accept either still in-flight or has errored.
    if (acceptError) {
        const signedInEmail = user?.primaryEmailAddress?.emailAddress ?? null
        const isMismatch = signedInEmail?.toLowerCase() !== info.email.toLowerCase()
        const redirectBack = `/accept-invitation?token=${encodeURIComponent(token)}`
        return (
            <AcceptErrorState
                error={acceptError}
                inviteEmail={info.email}
                signedInEmail={signedInEmail}
                isMismatch={isMismatch}
                onRetry={() => setAcceptError(null)}
                onSwitchAccount={() => switchAccountOnInvite(queryClient, signOut, redirectBack)}
            />
        )
    }

    return (
        <Shell>
            <div className="flex flex-col items-center text-center gap-4">
                <Loader2 className="w-8 h-8 animate-spin text-[hsl(var(--info))]" />
                <p className="text-muted-foreground">Joining {info.workspace_name}…</p>
            </div>
        </Shell>
    )
}

function SignUpInvitationState({ info, token }: { info: InvitationInfo; token: string }) {
    // Pre-fill email and offer sign-up; Clerk will route the user back here.
    const redirectBack = `/accept-invitation?token=${encodeURIComponent(token)}`
    return (
        <div className="min-h-screen flex items-center justify-center bg-background px-4 py-8 sm:px-6">
            <div className="relative z-10 w-full max-w-[400px] space-y-6">
                <header className="flex flex-col items-center text-center">
                    <div
                        aria-hidden="true"
                        className="mb-4 flex h-12 w-12 items-center justify-center rounded-full border border-border/60 bg-muted/60"
                    >
                        <Mail className="h-5 w-5 text-muted-foreground" />
                    </div>
                    <h1 className="text-2xl font-semibold tracking-tight text-foreground">
                        Join {info.workspace_name}
                    </h1>
                    <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                        {info.inviter_name ? `${info.inviter_name} invited you` : "You've been invited"} to collaborate as{' '}
                        <span className="font-medium text-foreground">{info.role}</span>.
                        <br />
                        Sign up with <span className="font-medium text-foreground">{info.email}</span> to accept.
                    </p>
                </header>

                <SignUp
                    appearance={{
                        elements: {
                            rootBox: 'w-full mx-auto',
                            cardBox: 'w-full shadow-none',
                            card: 'w-full bg-card border border-border rounded-2xl shadow-sm',
                        },
                    }}
                    initialValues={{ emailAddress: info.email }}
                    redirectUrl={redirectBack}
                    signInUrl={`/sign-in?redirect_url=${encodeURIComponent(redirectBack)}`}
                />

                <div className="flex justify-center">
                    <Link
                        href="/chat"
                        className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground transition-colors"
                    >
                        <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                        Back to chat
                    </Link>
                </div>
            </div>
        </div>
    )
}

interface AcceptErrorStateProps {
    error: string
    inviteEmail: string
    signedInEmail: string | null
    isMismatch: boolean
    onRetry: () => void
    onSwitchAccount: () => Promise<void>
}

function AcceptErrorState({
    error,
    inviteEmail,
    signedInEmail,
    isMismatch,
    onRetry,
    onSwitchAccount,
}: AcceptErrorStateProps) {
    const [switchingAccount, setSwitchingAccount] = useState(false)
    const [switchError, setSwitchError] = useState<string | null>(null)
    const handleSwitch = async () => {
        setSwitchingAccount(true)
        setSwitchError(null)
        try {
            await onSwitchAccount()
        } catch {
            setSwitchError('Could not sign out. Please try again.')
            setSwitchingAccount(false)
        }
    }
    return (
        <Shell>
            <div className="flex flex-col items-center text-center gap-4">
                <AlertCircle className="w-12 h-12 text-destructive" />
                <h1 className="text-2xl font-semibold">Could not accept invitation</h1>
                <p className="text-muted-foreground text-sm">{error}</p>
                {!isMismatch && (
                    <button
                        type="button"
                        data-testid="accept-invite-retry"
                        onClick={onRetry}
                        className="inline-flex items-center justify-center gap-1.5 rounded-md bg-primary px-4 py-2 text-xs font-medium text-primary-foreground hover:bg-primary/90"
                    >
                        <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        Retry
                    </button>
                )}
                {isMismatch && signedInEmail && (
                    <>
                        <p className="text-xs text-warning">
                            You&apos;re signed in as <span className="font-medium">{signedInEmail}</span>,
                            but the invite was sent to <span className="font-medium">{inviteEmail}</span>. Sign out and use the invited address.
                        </p>
                        <button
                            type="button"
                            data-testid="accept-invite-sign-out"
                            disabled={switchingAccount}
                            onClick={handleSwitch}
                            className="inline-flex items-center justify-center rounded-md bg-primary px-4 py-2 text-xs font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60"
                        >
                            {switchingAccount ? 'Signing out…' : 'Sign out and switch account'}
                        </button>
                        {switchError && <p className="text-xs text-destructive">{switchError}</p>}
                    </>
                )}
                <Link href="/chat" className="text-sm text-primary hover:text-primary/80">
                    Go to chat
                </Link>
            </div>
        </Shell>
    )
}

function Shell({ children }: { children: React.ReactNode }) {
    return (
        <div className="min-h-screen flex items-center justify-center bg-background px-6 py-12">
            <div className="relative z-10 w-full max-w-sm bg-card border border-border rounded-md p-8">
                {children}
            </div>
        </div>
    )
}

function ErrorState({ title, detail, cta }: { title: string; detail: string; cta?: { href: string; label: string } }) {
    return (
        <Shell>
            <div className="flex flex-col items-center text-center gap-4">
                <AlertCircle className="w-12 h-12 text-destructive" />
                <h1 className="text-2xl font-semibold">{title}</h1>
                <p className="text-muted-foreground text-sm">{detail}</p>
                <Link
                    href={cta?.href || '/sign-in'}
                    className="text-sm text-primary hover:text-primary/80"
                >
                    {cta?.label || 'Go to sign-in'}
                </Link>
            </div>
        </Shell>
    )
}

export default function AcceptInvitationPage() {
    // PRD-233 S7: invitations are a hosted-edition flow (Clerk-bound). Local
    // renders the notice; the Clerk hooks inside AcceptInvitationInner never run.
    if (!isRouteAvailableInEdition('/accept-invitation')) {
        return (
            <div className="min-h-screen flex items-center justify-center bg-background">
                <SaasOnlyNotice surface="Invitations" />
            </div>
        )
    }
    return (
        <Suspense fallback={<Shell><Loader2 className="w-8 h-8 animate-spin text-[hsl(var(--info))] mx-auto" /></Shell>}>
            <AcceptInvitationInner />
        </Suspense>
    )
}
