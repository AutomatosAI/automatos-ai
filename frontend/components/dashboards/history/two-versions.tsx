'use client'

/**
 * PRD-300 §5.10 (US-217) — "Show the two versions": each version's document, read through the one-version route, drawn
 * as a dashboard (`DashboardSurface`) side by side (one over the other on a narrow screen). A stored version holds no
 * figures, so its tiles say they wait for their figures: this shows how each version is laid out. A side with no
 * version says that nothing was shown before.
 */
import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { INERT_TILE } from '@/components/dashboards/tiles/tile-context'
import { useDashboardVersion } from '@/hooks/use-dashboard-history'
import { LOADING_VERSION, NOTHING_BEFORE } from '@/lib/dashboards/labels'
import { themeErrorMessage } from '@/lib/theme-host/api'

export interface VersionSide {
  readonly versionId: string | null
  readonly words: string
}

function OneVersion({ dashboardId, side }: { dashboardId: string; side: VersionSide }) {
  const version = useDashboardVersion(dashboardId, side.versionId ?? '')
  return (
    <section aria-label={side.words} className="flex min-w-0 flex-col gap-2" data-testid="one-version">
      <p className="font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{side.words}</p>
      {side.versionId === null && <p className="text-[13px] text-muted-foreground">{NOTHING_BEFORE}</p>}
      {side.versionId !== null && version.isLoading && <p className="text-[13px] text-muted-foreground">{LOADING_VERSION}</p>}
      {version.isError && <p role="alert" className="text-[13px] text-foreground">{themeErrorMessage(version.error)}</p>}
      {version.data !== undefined && <DashboardSurface messages={[version.data.document]} tile={INERT_TILE} />}
    </section>
  )
}

export function TwoVersions({ dashboardId, left, right }: { dashboardId: string; left: VersionSide; right: VersionSide }) {
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2" data-testid="two-versions">
      <OneVersion dashboardId={dashboardId} side={left} />
      <OneVersion dashboardId={dashboardId} side={right} />
    </div>
  )
}
