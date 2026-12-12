'use client'

/**
 * PRD-300 §5.8, §5.13 (US-212) — one dashboard, open: the title, the bar, then the tiles (`DashboardSurface` with the
 * read's `messages`, and the latest `/data`, re-read on Data's timer while the page is open). A tile's menu opens
 * "How this is made" for that tile; nothing else is given to it here, so a manager's tile menu holds that item alone.
 *
 * An id the server answers 404 for is the app's normal not-found, the same as any unknown address, so nobody learns
 * that a dashboard they may not open exists. A manager may open a dashboard whose first version still waits: nothing
 * is shown yet, and the page says so. For a manager, the tiles are drawn inside "changing by saying"
 * (../draft/change-by-saying.tsx: the "Tell Auto" bar pinned to the bottom of the dashboard, which a tile's menu "Ask
 * Auto about this tile" attaches the tile to, and an unsaved change drawn in place of the shown version); the notices
 * of a waiting change go between the bar and it. The bar's "Change this dashboard" and "History", the editor, the
 * notices, the history and a comparison are the manager's tools (../edit/managed-dashboard.tsx); a tile's menu
 * "Remove" removes it as an unsaved change.
 */
import { useMemo, useState } from 'react'
import { notFound, useRouter } from 'next/navigation'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { HowMadeSheet } from '@/components/dashboards/tiles/how-made-sheet'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { ErrorState, LoadingState } from '@/components/shared'
import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { useDashboard, useDashboardData } from '@/hooks/use-dashboard'
import { hasToolFeed } from '@/lib/dashboards/document'
import { DASHBOARD_FAILED_TITLE, LOADING_DASHBOARD, NOTHING_SHOWN_LINE, NOTHING_SHOWN_YET } from '@/lib/dashboards/labels'
import { statusOf } from '@/lib/dashboards/requests'
import type { DashboardAnswer } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { ManagedDashboard } from '../edit/managed-dashboard'
import { useDashboardTools } from '../edit/use-dashboard-tools'
import { DASHBOARDS_HREF } from '../page/hrefs'
import { AudienceDialog } from './audience-dialog'
import { DashboardBar } from './dashboard-bar'
import { DeleteDialog } from './delete-dialog'
import { howMadeFacts } from './how-made-facts'
import { useRefreshControl } from './use-refresh-control'

const NOT_FOUND = 404
const NOTHING_CHANGED: ReadonlySet<string> = new Set<string>()

type OpenDialog = 'audience' | 'delete' | null

/** The app's not-found for a dashboard the server does not answer. */
function Missing(): null {
  notFound()
}

function NothingShown() {
  return (
    <div className="flex flex-col items-start gap-2 rounded-xl border border-dashed border-border p-7" data-testid="nothing-shown">
      <p className="text-[15px] text-foreground">{NOTHING_SHOWN_YET}</p>
      <p className="text-[13px] text-muted-foreground">{NOTHING_SHOWN_LINE}</p>
    </div>
  )
}

function OpenBody({ id, answer, onDeleted }: { id: string; answer: DashboardAnswer; onDeleted: () => void }) {
  const manager = useIsWorkspaceManager()
  const workspace = useWorkspace().workspace?.name ?? ''
  const data = useDashboardData(id)
  const [dialog, setDialog] = useState<OpenDialog>(null)
  const [howMadeId, setHowMadeId] = useState<string | null>(null)
  const shownMessage = answer.messages[0]
  const stored = shownMessage !== undefined && hasToolFeed(shownMessage)
  const refreshedAt = data.data?.refreshed_at ?? answer.refreshed_at
  const control = useRefreshControl(id, refreshedAt, data.refetch)
  const canAsk = stored && !control.locked && !control.asking
  const tools = useDashboardTools(answer)

  const tile = useMemo<TileContextValue>(
    () => ({
      canManage: manager,
      refreshing: control.refreshing,
      changedIds: NOTHING_CHANGED,
      selectedId: null,
      onRefresh: canAsk ? control.ask : undefined,
      onHowMade: setHowMadeId,
    }),
    [manager, control.refreshing, control.ask, canAsk],
  )
  const facts = howMadeId === null ? null : howMadeFacts(answer.messages, data.data, howMadeId)
  const shownWith = (value: TileContextValue) =>
    shownMessage === undefined ? (
      <NothingShown />
    ) : (
      <DashboardSurface messages={answer.messages} data={data.data?.messages[0] ?? null} tile={value} />
    )

  return (
    <div className="flex w-full max-w-[1240px] flex-col gap-4" data-testid="open-dashboard">
      <div className="flex flex-col gap-3">
        <PageHeader title={answer.dashboard.title} titleAccent="" />
        <DashboardBar
          dashboard={answer.dashboard}
          manager={manager}
          workspace={workspace}
          shown={shownMessage !== undefined}
          stored={stored}
          refreshedAt={refreshedAt}
          control={control}
          onWhoCanSee={() => setDialog('audience')}
          onDelete={() => setDialog('delete')}
          onChangeDashboard={tools.startEditing}
          onHistory={() => tools.setHistory(true)}
        />
      </div>
      {manager ? (
        <ManagedDashboard answer={answer} data={data.data} tile={tile} renderShown={shownWith} tools={tools} />
      ) : (
        shownWith(tile)
      )}
      {facts !== null && (
        <HowMadeSheet
          open
          onOpenChange={(open) => {
            if (!open) setHowMadeId(null)
          }}
          label={facts.label}
          kind={facts.kind}
          feed={facts.feed}
          tones={facts.tones}
          dashboard={answer.dashboard}
        />
      )}
      {manager && (
        <>
          <AudienceDialog open={dialog === 'audience'} onOpenChange={(open) => setDialog(open ? 'audience' : null)} dashboard={answer.dashboard} workspace={workspace} />
          <DeleteDialog open={dialog === 'delete'} onOpenChange={(open) => setDialog(open ? 'delete' : null)} dashboard={answer.dashboard} onDeleted={onDeleted} />
        </>
      )}
    </div>
  )
}

export function OpenDashboard({ id }: { id: string }) {
  const router = useRouter()
  // Once deleted, the read is not asked for again while the page leaves: it would be a 404 by then.
  const [leaving, setLeaving] = useState(false)
  const read = useDashboard(leaving ? '' : id)
  const leave = () => {
    setLeaving(true)
    router.push(DASHBOARDS_HREF)
  }

  if (leaving || read.isLoading) return <LoadingState variant="page" label={LOADING_DASHBOARD} />
  if (read.isError) {
    if (statusOf(read.error) === NOT_FOUND) return <Missing />
    return <ErrorState title={DASHBOARD_FAILED_TITLE} description={themeErrorMessage(read.error)} onRetry={() => void read.refetch()} />
  }
  if (read.data === undefined) return <LoadingState variant="page" label={LOADING_DASHBOARD} />
  return <OpenBody id={id} answer={read.data} onDeleted={leave} />
}
