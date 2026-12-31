'use client'

import { PdlcConnectPage } from '@/components/pdlc/front/connect-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function ConnectAppPage() {
  return <PdlcPage>{(status) => <PdlcConnectPage status={status} />}</PdlcPage>
}
