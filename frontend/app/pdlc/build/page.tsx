'use client'

import { PdlcBuildPage } from '@/components/pdlc/front/build-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function BuildPage() {
  return <PdlcPage>{(status) => <PdlcBuildPage status={status} />}</PdlcPage>
}
