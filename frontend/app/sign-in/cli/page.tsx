'use client'

import { notFound } from 'next/navigation'
import { isEnterprise } from '@/lib/edition-name'
import { CliSignInConfirm } from '@/components/enterprise/cli-sign-in-confirm'

/**
 * PRD-309 Wave 4 (D9) — `/sign-in/cli`: confirmation page for Automatos-brokered PKCE CLI login.
 * Public under `/sign-in(.*)`, Enterprise edition only.
 */
export default function CliSignInPage() {
  if (!isEnterprise) {
    notFound()
  }
  return <CliSignInConfirm />
}
