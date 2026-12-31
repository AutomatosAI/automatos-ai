'use client'

import { PdlcHostingPage } from '@/components/pdlc/front/hosting-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function HostingPage() {
  return <PdlcPage wide><PdlcHostingPage /></PdlcPage>
}
