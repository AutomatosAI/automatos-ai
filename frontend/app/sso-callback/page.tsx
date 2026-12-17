'use client'

import React, { Component, Suspense } from 'react'
import Link from 'next/link'
import { AuthenticateWithRedirectCallback } from '@clerk/nextjs'
import { redirect, useSearchParams } from 'next/navigation'
import { AlertCircle, Loader2 } from 'lucide-react'
import { isRouteAvailableInEdition } from '@/lib/auth-edition'
import { sanitizeRedirectUrl } from '@/lib/auth-redirect'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'

interface ErrorBoundaryState {
  errorMessage: string | null
}

class SSOCallbackErrorBoundary extends Component<{ children: React.ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { errorMessage: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { errorMessage: error?.message || 'We could not complete sign-in. Please try again.' }
  }

  render() {
    if (this.state.errorMessage) {
      return <SSOCallbackErrorView message={this.state.errorMessage} />
    }
    return this.props.children
  }
}

function SSOCallbackErrorView({ message }: { message: string }) {
  return (
    <Card className="w-full max-w-md border-border bg-card">
      <CardHeader className="text-center space-y-1">
        <CardTitle className="text-xl font-bold text-foreground">Authentication failed</CardTitle>
        <CardDescription className="text-muted-foreground">
          We couldn&apos;t finish signing you in.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <Alert variant="destructive" className="bg-destructive/10 border-destructive/20 text-destructive">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{message}</AlertDescription>
        </Alert>
        <Button asChild className="w-full font-medium">
          <Link href="/sign-up">Back to sign up</Link>
        </Button>
      </CardContent>
    </Card>
  )
}

function SSOCallbackLoadingShell() {
  return (
    <Card className="w-full max-w-md border-border bg-card" role="status" aria-live="polite">
      <CardHeader className="text-center space-y-2 pb-4">
        <div className="flex justify-center">
          <Loader2 className="h-8 w-8 animate-spin text-primary" aria-hidden="true" />
        </div>
        <CardTitle className="text-xl font-bold text-foreground">Completing sign-in...</CardTitle>
        <CardDescription className="text-muted-foreground">
          Please wait while we finish setting up your account.
        </CardDescription>
      </CardHeader>
    </Card>
  )
}

function SSOCallbackContent() {
  const searchParams = useSearchParams()
  const callbackError = searchParams?.get('error_description') || searchParams?.get('error')
  const redirectTarget = sanitizeRedirectUrl(searchParams?.get('redirect_url'))

  if (callbackError) {
    return <SSOCallbackErrorView message={callbackError} />
  }

  return (
    <SSOCallbackErrorBoundary>
      <SSOCallbackLoadingShell />
      <AuthenticateWithRedirectCallback
        signInFallbackRedirectUrl={redirectTarget}
        signUpFallbackRedirectUrl={redirectTarget}
      />
    </SSOCallbackErrorBoundary>
  )
}

export default function SSOCallbackPage() {
  // PRD-233 S7: Clerk's SSO return leg — no login in the local edition; send home.
  if (!isRouteAvailableInEdition('/sso-callback')) {
    redirect('/')
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-background px-6 py-12">
      <Suspense fallback={<SSOCallbackLoadingShell />}>
        <SSOCallbackContent />
      </Suspense>
    </div>
  )
}
