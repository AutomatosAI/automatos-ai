'use client'

import { DashboardsGate } from '@/components/dashboards/page/dashboards-gate'
import { DashboardsHome } from '@/components/dashboards/page/dashboards-home'
import { MainLayout } from '@/components/layout/main-layout'

/**
 * PRD-300 §5.13 (US-211) — /dashboards: the workspace's dashboards. It opens the first one this person may open, or,
 * with none, the first visit (components/dashboards/page/dashboards-home.tsx). It is there only while the workspace
 * has dashboards on; otherwise the address is the app's normal not-found (components/dashboards/page/
 * dashboards-gate.tsx). Host-owned: no theme can replace it, and a theme's frame draws around it through MainLayout.
 */
export const dynamic = 'force-dynamic'

export default function DashboardsPage() {
  return (
    <MainLayout>
      <DashboardsGate>
        <DashboardsHome />
      </DashboardsGate>
    </MainLayout>
  )
}
