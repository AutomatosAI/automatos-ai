'use client'

import React, { Component, Suspense } from 'react'
import { AuthenticateWithRedirectCallback } from '@clerk/nextjs'
import { AlertCircle, Loader2 } from 'lucide-react'
import Link from 'next/link'
import { redirect, useSearchParams } from 'next/navigation'
import { isRouteAvailableInEdition } from '@/lib/auth-edition'
import { getSafeRedirectUrl } from '@/lib/safe-redirect'

const DEFAULT_CALLBACK_ERROR = "We couldn't complete your sign-in. Please try again."

function CallbackShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-screen flex items-center justify-center bg-background px-6 py-12">
      <div className="relative z-10 w-full max-w-md rounded-lg border border-border bg-card p-8 text-center text-card-foreground shadow-sm">
        {children}
      </div>
    </div>
  )
}

function CallbackLoadingContent({ children }: { children?: React.ReactNode }) {
  return (
    <div className="space-y-4" role="status" aria-live="polite">
      <Loader2
        className="mx-auto h-8 w-8 animate-spin text-primary"
        aria-hidden="true"
      />
      <div className="space-y-1">
        <h1 className="text-lg font-semibold text-foreground">
          Completing sign-in...
        </h1>
        <p className="text-sm text-muted-foreground">
          Please wait while we finish authenticating your account.
        </p>
      </div>
      {children}
      <div className="pt-2 space-y-1.5 text-xs text-muted-foreground">
        <p>
          Taking too long or ran into an issue?{' '}
          <Link
            href="/sign-in"
            className="font-medium text-primary hover:text-primary/80 hover:underline"
          >
            Back to sign in
          </Link>
        </p>
        <p>
          New here?{' '}
          <Link
            href="/sign-up"
            className="font-medium text-muted-foreground hover:text-foreground hover:underline"
          >
            Create an account
          </Link>
        </p>
      </div>
    </div>
  )
}

function CallbackErrorContent({ message }: { message: string }) {
  return (
    <div className="space-y-4" role="alert">
      <AlertCircle
        className="mx-auto h-8 w-8 text-destructive"
        aria-hidden="true"
      />
      <div className="space-y-1">
        <h1 className="text-lg font-semibold text-foreground">
          Authentication failed
        </h1>
        <p className="text-sm text-muted-foreground">{message}</p>
      </div>
      <div className="pt-2 flex flex-col items-center gap-3">
        <Link
          href="/sign-in"
          className="inline-flex items-center justify-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90 transition-colors"
        >
          Back to sign in
        </Link>
        <Link
          href="/sign-up"
          className="text-xs font-medium text-muted-foreground hover:text-foreground hover:underline transition-colors"
        >
          Create an account
        </Link>
      </div>
    </div>
  )
}

interface ErrorBoundaryState {
  errorMessage: string | null
}

class CallbackErrorBoundary extends Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { errorMessage: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { errorMessage: error?.message || DEFAULT_CALLBACK_ERROR }
  }

  componentDidCatch(error: Error): void {
    console.error('SSO callback error:', error)
  }

  render() {
    if (this.state.errorMessage) {
      return <CallbackErrorContent message={this.state.errorMessage} />
    }
    return this.props.children
  }
}

function SSOCallbackInner() {
  const searchParams = useSearchParams()
  const callbackError =
    searchParams?.get('error_description') || searchParams?.get('error')
  const fallbackRedirectUrl = getSafeRedirectUrl(
    searchParams?.get('redirect_url'),
  )

  if (callbackError) {
    return <CallbackErrorContent message={callbackError} />
  }

  return (
    <CallbackErrorBoundary>
      <CallbackLoadingContent>
        <AuthenticateWithRedirectCallback
          signInUrl="/sign-in"
          signUpUrl="/sign-up"
          signInFallbackRedirectUrl={fallbackRedirectUrl}
          signUpFallbackRedirectUrl={fallbackRedirectUrl}
        />
      </CallbackLoadingContent>
    </CallbackErrorBoundary>
  )
}

export default function SSOCallbackPage() {
  // PRD-233 S7: Clerk's SSO return leg — no login in the local edition; send home.
  if (!isRouteAvailableInEdition('/sso-callback')) {
    redirect('/')
  }

  return (
    <CallbackShell>
      <Suspense fallback={<CallbackLoadingContent />}>
        <SSOCallbackInner />
      </Suspense>
    </CallbackShell>
  )
}
