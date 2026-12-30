'use client'

import { MainLayout } from '@/components/layout/main-layout'
import { PdlcAppsView } from '@/components/pdlc/pdlc-apps-view'
import { PdlcGate } from '@/components/pdlc/pdlc-gate'

export const dynamic = 'force-dynamic'

export default function PdlcCompoundPage() {
  return (
    <MainLayout>
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        <PdlcGate>{(status) => <PdlcAppsView moduleStatus={status} initialTab="compound" />}</PdlcGate>
      </div>
    </MainLayout>
  )
}
