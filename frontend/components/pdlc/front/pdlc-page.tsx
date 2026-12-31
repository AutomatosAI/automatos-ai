'use client'

import { MainLayout } from '@/components/layout/main-layout'
import { cn } from '@/lib/utils'
import { PdlcGate, type PdlcGateProps } from '../pdlc-gate'

/** The shell every PDLC page is drawn in: the app's own, and the module's gate. `wide` is for the pages of tables. */
export function PdlcPage({ children, wide = false }: PdlcGateProps & { readonly wide?: boolean }) {
  return (
    <MainLayout>
      <div className={cn('min-w-0 sm:px-2 sm:py-2', wide && 'mx-auto max-w-6xl')}>
        <PdlcGate>{children}</PdlcGate>
      </div>
    </MainLayout>
  )
}
