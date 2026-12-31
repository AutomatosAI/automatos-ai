'use client'

import { useParams } from 'next/navigation'

import { PdlcAppPage } from '@/components/pdlc/front/app-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function AppPage() {
  const appId = useParams<{ id: string }>()?.id ?? ''
  return <PdlcPage>{(status) => <PdlcAppPage key={appId} appId={appId} status={status} />}</PdlcPage>
}
