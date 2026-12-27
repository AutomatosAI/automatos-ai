'use client'

import { useEffect } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { Loader2 } from 'lucide-react'
import { apiClient } from '@/lib/api-client'

// What this page posts to the window that opened it: the Tools page, the inline
// connect card and the Socials connect button all listen for it.
const CONNECTED_MESSAGE = 'COMPOSIO_CONNECTED'

/**
 * How the sign-in came out: connected, ended, or not settled yet (still under way,
 * or the backend could not tell). Only the first two are reported to the opener: a
 * sign-in that has not settled is no failure, and every opener refetches when this
 * window closes or its page gets the focus back.
 */
type Outcome = 'connected' | 'ended' | 'unsettled'

/** The callback route's `outcome`: its own words, never the connection row's status. */
interface CallbackAnswer {
    outcome?: 'connected' | 'pending' | 'ended'
}

/**
 * Ask the backend how the app's sign-in came out. The backend settles the
 * connection from Composio's own record (PRD-286 R1); what the provider put in
 * the redirect's query string is never trusted, so none of it is sent.
 */
async function settleApp(appName: string, alias?: string): Promise<Outcome> {
    try {
        const qs = alias ? `?alias=${encodeURIComponent(alias)}` : ''
        const answer = await apiClient.post<CallbackAnswer>(
            `/api/composio/connect/${encodeURIComponent(appName)}/callback${qs}`
        )
        if (answer?.outcome === 'connected' || answer?.outcome === 'ended') return answer.outcome
        return 'unsettled'
    } catch (err) {
        console.warn('Could not settle the connection with the backend:', err)
        return 'unsettled'
    }
}

/**
 * The provider dropped our query string: we no longer know which app this is,
 * but the backend can settle every pending connection against Composio in one
 * call. What it settled may be another app, so nothing is reported: each opener
 * refetches on close or focus and reads its own app from its own list.
 */
async function settleEveryPending(): Promise<Outcome> {
    try {
        await apiClient.post('/api/tools/refresh-connections')
    } catch (err) {
        console.warn('Could not refresh pending connections:', err)
    }
    return 'unsettled'
}

export default function ComposioCallbackPage() {
    const searchParams = useSearchParams()
    const router = useRouter()

    useEffect(() => {
        const appName = searchParams?.get('connected')?.toUpperCase() || undefined
        const alias = searchParams?.get('alias')?.trim() || undefined

        // Settle with the backend FIRST (it must complete before the window
        // closes), then report the backend's answer to the window that opened
        // this one: connected, or ended. Not settled yet: no message, just close.
        const report = async () => {
            const outcome = appName ? await settleApp(appName, alias) : await settleEveryPending()
            if (window.opener) {
                if (outcome !== 'unsettled') {
                    window.opener.postMessage(
                        { type: CONNECTED_MESSAGE, app: appName, connected: outcome === 'connected' },
                        window.location.origin,
                    )
                }
                window.close()
            } else if (!appName) {
                router.push('/tools')
            } else {
                const params = new URLSearchParams({ connect_app: appName })
                if (outcome === 'ended') {
                    params.set('error', 'connection_failed')
                } else {
                    params.set('connect_result', outcome)
                }
                router.push(`/tools?${params.toString()}`)
            }
        }

        void report()
    }, [searchParams, router])

    return (
        <div className="flex flex-col items-center justify-center min-h-screen bg-background text-foreground">
            <Loader2 className="w-12 h-12 text-[hsl(var(--info))] animate-spin mb-4" />
            <h2 className="text-xl font-semibold">Connecting</h2>
            <p className="text-muted-foreground">Wrapping things up. This usually finishes in under a second.</p>
        </div>
    )
}
