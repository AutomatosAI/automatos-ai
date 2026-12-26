'use client'

import { useParams } from 'next/navigation'

import { MainLayout } from '@/components/layout/main-layout'
import { PdlcChangeProofView } from '@/components/pdlc/pdlc-change-proof-view'
import { PdlcGate } from '@/components/pdlc/pdlc-gate'

export const dynamic = 'force-dynamic'

export default function PdlcChangeProofPage() {
  const params = useParams<{ runId: string }>()
  const runId = typeof params?.runId === 'string' ? params.runId : ''

  return (
    <MainLayout>
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        <PdlcGate>
          <PdlcChangeProofView runId={runId} />
        </PdlcGate>
      </div>
    </MainLayout>
  )
}
