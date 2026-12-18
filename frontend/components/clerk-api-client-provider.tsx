'use client'

import { useAuth } from '@clerk/nextjs'
import { usePathname } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import { SaasSessionEndedDialog } from '@/components/auth/saas-session-ended-dialog'
import { apiClient } from '@/lib/api-client'
import { onUnauthorized } from '@/lib/api-unauthorized'
import { isSaaS } from '@/lib/auth-edition'
import { setDraftOwner, settleKeptDraft } from '@/lib/enterprise/kept-chat-draft'
import { isPublicPath } from '@/lib/public-routes'

const SIGN_IN_PATH = '/sign-in'

function isSignInRoute(pathname: string | null): boolean {
    return pathname === SIGN_IN_PATH || (pathname ?? '').startsWith(`${SIGN_IN_PATH}/`)
}

function isSuppressedPath(pathname: string | null): boolean {
    return isSignInRoute(pathname) || isPublicPath(pathname)
}

/**
 * Clerk API Client Initializer
 *
 * Sets up the API client to use Clerk JWT tokens for authentication and listens for
 * HTTP 401 responses in SaaS mode to show a non-dismissible session-ended modal.
 * This component should be rendered once at the app root level.
 */
export function ClerkApiClientProvider({ children }: { children: React.ReactNode }) {
    const { getToken, isLoaded, userId } = useAuth()
    const pathname = usePathname()
    const [sessionEnded, setSessionEnded] = useState(false)

    // Install token getter synchronously (during render) to avoid race conditions
    // where React Query fires before the first useEffect runs.
    const configuredRef = useRef(false)
    const getTokenRef = useRef(getToken)
    getTokenRef.current = getToken

    const pathnameRef = useRef(pathname)
    pathnameRef.current = pathname

    const lastUserIdRef = useRef<string | null>(null)

    if (!configuredRef.current) {
        apiClient.setClerkTokenGetter(async () => {
            try {
                // Don't gate on `isLoaded`; `getToken()` is the source of truth and will
                // throw/return null when not ready.
                return await getTokenRef.current()
            } catch (error) {
                console.error('Failed to get Clerk token:', error)
                return null
            }
        })
        configuredRef.current = true
        console.log('✅ API Client configured with Clerk authentication')
    }

    // Register a single 401 listener for the SaaS session; concurrent 401s coalesce into one modal.
    useEffect(() => {
        if (!isSaaS) return undefined
        settleKeptDraft()
        return onUnauthorized(() => {
            if (isSuppressedPath(pathnameRef.current)) return
            setSessionEnded(true)
        })
    }, [])

    // Sync chat draft ownership with Clerk userId. While the session-ended modal is open,
    // retain the last known owner so clicking "Sign in again" can still preserve the draft.
    useEffect(() => {
        if (!isSaaS) return
        if (userId) {
            if (lastUserIdRef.current !== userId) {
                setSessionEnded(false)
            }
            lastUserIdRef.current = userId
            setDraftOwner(userId)
        } else if (isLoaded && !sessionEnded) {
            lastUserIdRef.current = null
            setDraftOwner(null)
        }
    }, [isLoaded, userId, sessionEnded])

    // Clear ended state if the user lands on a sign-in route.
    useEffect(() => {
        if (isSignInRoute(pathname)) {
            setSessionEnded(false)
        }
    }, [pathname])

    // Keep a log for debugging (optional, harmless)
    useEffect(() => {
        // eslint-disable-next-line no-console
        console.log('[CLERK] isLoaded:', isLoaded)
    }, [isLoaded])

    const showSessionEnded = isSaaS && sessionEnded && !isSuppressedPath(pathname)

    return (
        <>
            {children}
            {showSessionEnded && <SaasSessionEndedDialog />}
        </>
    )
}
