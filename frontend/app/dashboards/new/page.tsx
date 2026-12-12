'use client'

import { DashboardsGate } from '@/components/dashboards/page/dashboards-gate'
import { NewDashboardHome } from '@/components/dashboards/page/new-dashboard-home'
import { MainLayout } from '@/components/layout/main-layout'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — /dashboards/new: a new dashboard, described to Auto
 * (the side menu's "New dashboard", and "Describe a new dashboard" on a first visit). There only while the workspace
 * has dashboards on, as /dashboards is (components/dashboards/page/dashboards-gate.tsx).
 */
export const dynamic = 'force-dynamic'

export default function NewDashboardPage() {
  return (
    <MainLayout>
      <DashboardsGate>
        <NewDashboardHome />
      </DashboardsGate>
    </MainLayout>
  )
}
