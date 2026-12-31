'use client'

import { PdlcCheckPage } from '@/components/pdlc/front/check-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function CheckChangePage() {
  return <PdlcPage>{(status) => <PdlcCheckPage status={status} />}</PdlcPage>
}
