'use client'

import { useState } from 'react'

import { useCanManagePdlc } from '../pdlc-change-proof-helpers'
import { PdlcDeployTargetsPanel } from '../pdlc-deploy-targets-panel'
import { FrontHeader } from '@/components/pdlc/front/front-header'

/** `/pdlc/targets?connect=cluster` opens the form that connects one: the link other pages give for it. */
function asksForCluster(): boolean {
  return new URLSearchParams(window.location.search).get('connect') === 'cluster'
}

/** `/pdlc/targets`: where the apps run. */
export function PdlcHostingPage() {
  const canManage = useCanManagePdlc()
  const [openCluster] = useState(asksForCluster)
  return (
    <div className="space-y-6 pb-24">
      <FrontHeader title="Hosting" lede="The places your apps can run, and whether each one answers." />
      <PdlcDeployTargetsPanel canManage={canManage} openCluster={openCluster} />
    </div>
  )
}
