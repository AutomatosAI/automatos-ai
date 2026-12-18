'use client'

import { SignUp } from '@clerk/nextjs'
import { redirect } from 'next/navigation'
import { LegalLinks } from '@/components/auth/legal-links'
import { isSaaS } from '@/lib/auth-edition'
import { PRIVACY_POLICY_URL, TERMS_URL } from '@/lib/legal-links'

const SIGN_UP_APPEARANCE = {
  elements: {
    rootBox: 'mx-auto',
    card: 'bg-card border border-border text-card-foreground',
    headerTitle: 'text-foreground',
    headerSubtitle: 'text-muted-foreground',
    socialButtonsBlockButton:
      'bg-card hover:bg-secondary text-foreground border border-border rounded-md',
    socialButtonsBlockButtonText: 'text-foreground',
    dividerLine: 'bg-border',
    dividerText: 'text-muted-foreground',
    formFieldLabel: 'text-foreground',
    formFieldInput:
      'bg-background border border-border text-foreground placeholder:text-muted-foreground rounded-md',
    formFieldInputShowPasswordButton: 'text-muted-foreground hover:text-foreground',
    formButtonPrimary:
      'bg-primary hover:bg-primary/90 text-primary-foreground rounded-md',
    formResendCodeLink: 'text-primary hover:text-primary/80',
    otpCodeFieldInput:
      'bg-background border border-border text-foreground rounded-md',
    identityPreviewText: 'text-foreground',
    identityPreviewEditButton: 'text-primary hover:text-primary/80',
    footerActionText: 'text-muted-foreground',
    footerActionLink: 'text-primary hover:text-primary/80',
  },
  layout: {
    privacyPageUrl: PRIVACY_POLICY_URL,
    termsPageUrl: TERMS_URL,
  },
}

export default function SignUpPage() {
  // PRD-175 (F008): there is no signup in the `local` edition — send visitors home.
  if (!isSaaS) {
    redirect('/')
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-background px-6 py-12">
      <div className="relative z-10 w-full max-w-md space-y-4">
        <SignUp
          appearance={SIGN_UP_APPEARANCE}
          signInUrl="/sign-in"
          fallbackRedirectUrl="/"
        />
        <LegalLinks />
      </div>
    </div>
  )
}
