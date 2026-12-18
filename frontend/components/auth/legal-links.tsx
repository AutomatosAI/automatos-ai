'use client'

import { PRIVACY_POLICY_URL, TERMS_URL } from '@/lib/legal-links'

const LEGAL_LINK_CLASS = 'hover:text-foreground hover:underline transition-colors'

/** Privacy and Terms links on the company site, shown below auth cards on every step. */
export function LegalLinks() {
  return (
    <p className="text-center text-xs text-muted-foreground">
      <a href={PRIVACY_POLICY_URL} target="_blank" rel="noopener noreferrer" className={LEGAL_LINK_CLASS}>
        Privacy
      </a>
      {' · '}
      <a href={TERMS_URL} target="_blank" rel="noopener noreferrer" className={LEGAL_LINK_CLASS}>
        Terms
      </a>
    </p>
  )
}
