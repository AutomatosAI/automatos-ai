'use client'

import { PdlcHomePage } from '@/components/pdlc/front/home-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function PdlcFrontPage() {
  return <PdlcPage>{(status) => <PdlcHomePage status={status} />}</PdlcPage>
}
