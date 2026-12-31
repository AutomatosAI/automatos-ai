'use client'

import { useParams } from 'next/navigation'

import { PdlcChangePage } from '@/components/pdlc/front/change-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function ChangePage() {
  const runId = useParams<{ runId: string }>()?.runId ?? ''
  return <PdlcPage>{(status) => <PdlcChangePage key={runId} runId={runId} status={status} />}</PdlcPage>
}
