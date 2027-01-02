'use client'

import { PageHeader } from '@/components/shared'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'
import { PdlcTrajectoriesPanel } from '@/components/pdlc/pdlc-trajectories-panel'

export const dynamic = 'force-dynamic'

export default function PdlcTrajectoriesRoute() {
  return (
    <PdlcPage wide>
      {() => (
        <div className="space-y-6">
          <PageHeader
            title="Trajectories"
            titleAccent="ATIF v2.0"
            eyebrow="PDLC · ATIF v2.0"
            lede="Inspect agent runs, crash-recovered sandbox actions, cross-runtime analytics, and imported CLI transcripts."
          />
          <PdlcTrajectoriesPanel />
        </div>
      )}
    </PdlcPage>
  )
}
