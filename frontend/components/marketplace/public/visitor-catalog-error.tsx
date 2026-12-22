'use client'

/**
 * Graceful error card for signed-out Marketplace catalog failures: replaces a stalled loading state
 * with a clear message, a Try again action, and a Sign in link carrying the visitor's return path.
 */
import Link from 'next/link'
import { usePathname, useSearchParams } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { isEnterprise } from '@/lib/auth-edition'
import { MARKETPLACE_PATH, remember, safeReturnPath, signInUrl } from '@/lib/marketplace/return-after-sign-in'

import {
  CATALOG_ERROR_ENTERPRISE_HINT,
  CATALOG_ERROR_RETRY,
  CATALOG_ERROR_SAAS_HINT,
  catalogErrorTitle,
} from './copy'
import { VISITOR_SIGN_IN } from './visitor-header'

interface VisitorCatalogErrorProps {
  readonly subject: string
  readonly onRetry: () => void
  readonly retrying?: boolean
}

export function VisitorCatalogError({ subject, onRetry, retrying = false }: VisitorCatalogErrorProps) {
  const pathname = usePathname() ?? MARKETPLACE_PATH
  const query = useSearchParams()?.toString() ?? ''
  const returnPath = safeReturnPath(query ? `${pathname}?${query}` : pathname) ?? MARKETPLACE_PATH
  const hint = isEnterprise ? CATALOG_ERROR_ENTERPRISE_HINT : CATALOG_ERROR_SAAS_HINT

  return (
    <section
      aria-live="polite"
      role="alert"
      data-testid="visitor-catalog-error"
      className="pt-2"
    >
      <div className="flex w-full flex-col items-center rounded-2xl border border-border bg-card px-8 py-14 text-center">
        <h2 className="mb-2 text-lg font-medium text-foreground">{catalogErrorTitle(subject)}</h2>
        <p className="mb-7 max-w-md text-sm text-muted-foreground">{hint}</p>
        <div className="flex items-center justify-center gap-3">
          <Button type="button" size="sm" disabled={retrying} onClick={onRetry}>
            {CATALOG_ERROR_RETRY}
          </Button>
          <Button asChild variant="outline" size="sm">
            <Link href={signInUrl(returnPath)} onClick={() => remember(returnPath)}>
              {VISITOR_SIGN_IN}
            </Link>
          </Button>
        </div>
      </div>
    </section>
  )
}
