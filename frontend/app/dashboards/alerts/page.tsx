'use client'

import { WorkspaceAlertsPanel } from '@/components/dashboards/alerts/workspace-alerts-panel'
import { DashboardsGate } from '@/components/dashboards/page/dashboards-gate'
import { MainLayout } from '@/components/layout/main-layout'

/**
 * PRD-309 Wave 3 — `/dashboards/alerts`: workspace-scoped threshold & infrastructure alert history.
 */
export const dynamic = 'force-dynamic'

export default function DashboardAlertsPage() {
  return (
    <MainLayout>
      <DashboardsGate>
        <WorkspaceAlertsPanel />
      </DashboardsGate>
    </MainLayout>
  )
}
