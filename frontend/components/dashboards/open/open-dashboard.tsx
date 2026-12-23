'use client'

/**
 * PRD-300 §5.8, §5.13 (US-212) and the page at rest (owner's decision of 12 Dec 2026) — one dashboard, open: its title
 * with, beside it, Edit for a manager and the "⋯" menu (./title-actions.tsx: who made it, who can see it, when it was
 * refreshed and what it was described as for anyone; Refresh, History, Who can see it and Delete for a manager), then
 * the tiles (`DashboardSurface` with the read's `messages`, and the latest `/data`, re-read on Data's timer while the
 * page is open), full width. A tile's menu opens "How this is made" for that tile.
 *
 * An id the server answers 404 for is the app's normal not-found, the same as any unknown address, so nobody learns
 * that a dashboard they may not open exists. A manager may open a dashboard whose first version still waits: nothing
 * is shown yet, and the page says so. At rest the page is only the tiles. For a manager, Edit (or a tile's "Ask Auto
 * about this tile") turns on editing: the tile frames and the Tell Auto bar (../edit/managed-dashboard.tsx, with the
 * notices of a waiting change, the history and a comparison); Done, a save or Discard end it.
 */
import type { Route } from 'next'
import Link from 'next/link'
import { useCallback, useMemo, useRef, useState } from 'react'
import { notFound, useRouter } from 'next/navigation'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { HowMadeSheet } from '@/components/dashboards/tiles/how-made-sheet'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { ErrorState, LoadingState } from '@/components/shared'
import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { useDashboard, useDashboardData } from '@/hooks/use-dashboard'
import { apiClient } from '@/lib/api-client'
import { withSession } from '@/lib/enterprise/session-transport'
import { hasDatasourceFeed, hasToolFeed } from '@/lib/dashboards/document'
import { DASHBOARD_FAILED_TITLE, LOADING_DASHBOARD, NOTHING_SHOWN_LINE, NOTHING_SHOWN_YET } from '@/lib/dashboards/labels'
import { statusOf } from '@/lib/dashboards/requests'
import type { DashboardAnswer } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { cn } from '@/lib/utils'

import { ManagedDashboard } from '../edit/managed-dashboard'
import { useDashboardTools } from '../edit/use-dashboard-tools'
import { DASHBOARDS_HREF } from '../page/hrefs'
import { AudienceDialog } from './audience-dialog'
import { DeleteDialog } from './delete-dialog'
import { howMadeFacts } from './how-made-facts'
import { TitleActions } from './title-actions'
import { useEditMode } from './use-edit-mode'
import { useRefreshControl } from './use-refresh-control'

const NOT_FOUND = 404
const NOTHING_CHANGED: ReadonlySet<string> = new Set<string>()

type OpenDialog = 'audience' | 'delete' | null
/** While editing, room under the last tiles & Add-to-dashboard control so they scroll clear of the Tell Auto dock. */
const EDITING_PAD = 'pb-44'
/** At rest, room for the Ask Auto button where a theme's frame draws the page; ask-auto-room.css gives it elsewhere. */
const RESTING_PAD = 'pb-24'

function safeRelativeTarget(raw: unknown): Route | null {
  if (typeof raw !== 'string' || !raw.startsWith('/') || raw.startsWith('//') || /[\x00-\x1f\x7f\\]/.test(raw)) return null
  try {
    const parsed = new URL(raw, window.location.origin)
    if (parsed.origin !== window.location.origin || !parsed.pathname.startsWith('/') || parsed.pathname.startsWith('//')) {
      return null
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}` as Route
  } catch {
    return null
  }
}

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
  const router = useRouter()
  const manager = useIsWorkspaceManager()
  const activeWorkspace = useWorkspace().workspace
  const workspace = activeWorkspace?.name ?? ''
  const role = activeWorkspace?.role
  const data = useDashboardData(id)
  const [dialog, setDialog] = useState<OpenDialog>(null)
  const [howMadeId, setHowMadeId] = useState<string | null>(null)
  const [investigatingFeed, setInvestigatingFeed] = useState<string | null>(null)
  const [investigateError, setInvestigateError] = useState<string | null>(null)
  const [investigateTarget, setInvestigateTarget] = useState<Route | null>(null)
  const investigatingRef = useRef(false)
  const shownMessage = answer.messages[0]
  const stored = shownMessage !== undefined && hasToolFeed(shownMessage)
  const hasLive = shownMessage !== undefined && hasDatasourceFeed(shownMessage)
  const canInvestigate = hasLive && (manager || answer.can_change || role === 'editor')
  const refreshedAt = data.data?.refreshed_at ?? answer.refreshed_at
  const control = useRefreshControl(id, refreshedAt, data.refetch)
  const canAsk = stored && !control.locked && !control.asking
  const tools = useDashboardTools(answer)
  const edit = useEditMode(tools)

  const handleInvestigateSpike = useCallback(
    async (feedKey: string) => {
      if (investigatingRef.current) return
      investigatingRef.current = true
      setInvestigatingFeed(feedKey)
      setInvestigateError(null)
      setInvestigateTarget(null)
      try {
        const headers = await apiClient.getAuthHeaders()
        const url = `${apiClient.getBaseUrl()}/api/dashboards/${encodeURIComponent(id)}/tiles/${encodeURIComponent(feedKey)}/investigate`
        const resp = await fetch(
          url,
          withSession({
            method: 'POST',
            headers: { ...headers, 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'auto' }),
          }),
        )
        if (!resp.ok) {
          setInvestigateError(`Could not start investigation (HTTP ${resp.status}).`)
          return
        }
        const payload = (await resp.json()) as { url?: string }
        const target = safeRelativeTarget(payload.url)
        if (target !== null) {
          setInvestigateTarget(target)
          router.push(target)
        }
      } catch {
        setInvestigateError('Could not start investigation. Check your connection and try again.')
      } finally {
        investigatingRef.current = false
        setInvestigatingFeed(null)
      }
    },
    [id, router],
  )

  const tile = useMemo<TileContextValue>(
    () => ({
      canManage: manager,
      refreshing: control.refreshing,
      changedIds: NOTHING_CHANGED,
      selectedId: null,
      onRefresh: canAsk ? control.ask : undefined,
      onHowMade: setHowMadeId,
      onInvestigateSpike: canInvestigate ? (fk) => { void handleInvestigateSpike(fk) } : undefined,
      investigatingFeed,
    }),
    [manager, control.refreshing, control.ask, canAsk, canInvestigate, handleInvestigateSpike, investigatingFeed],
  )
  const facts = howMadeId === null ? null : howMadeFacts(answer.messages, data.data, howMadeId)
  const shownWith = (value: TileContextValue) =>
    shownMessage === undefined ? (
      <NothingShown />
    ) : (
      <DashboardSurface messages={answer.messages} data={data.data?.messages[0] ?? null} tile={value} />
    )
  const actions = (
    <TitleActions
      edit={manager ? edit : null}
      dashboard={answer.dashboard}
      manager={manager}
      workspace={workspace}
      shown={shownMessage !== undefined}
      stored={stored}
      refreshedAt={refreshedAt}
      control={control}
      onWhoCanSee={() => setDialog('audience')}
      onDelete={() => setDialog('delete')}
      onHistory={() => tools.setHistory(true)}
    />
  )

  const editing = manager && edit.on
  return (
    <div
      className={cn('flex w-full flex-col gap-4', editing ? EDITING_PAD : RESTING_PAD)}
      data-own-room={editing ? undefined : ''}
      data-testid="open-dashboard"
    >
      <PageHeader title={answer.dashboard.title} titleAccent="" actions={actions} />
      {investigateError && (
        <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
          {investigateError}
        </div>
      )}
      {investigateTarget && (
        <div role="status" data-testid="investigate-started-banner" className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-success/40 bg-success/10 px-3 py-2 text-xs text-foreground">
          <span>Investigation started.</span>
          <Link href={investigateTarget} className="font-medium underline underline-offset-2">
            Open investigation
          </Link>
        </div>
      )}
      {manager ? (
        <ManagedDashboard answer={answer} data={data.data} tile={tile} renderShown={shownWith} tools={tools} edit={edit} />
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
