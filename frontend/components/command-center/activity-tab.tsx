'use client'

/**
 * ActivityTab — merged Feed + History stream for the Command Centre.
 *
 * One event stream from `useActivityFeed`. Two real interactions:
 *  - Density toggle (Cards / Table)
 *  - Filter pills toggle the `types` filter passed to the API; the Errors
 *    pill toggles a status=failed filter on top.
 *  - Clicking a row routes to the live execution viewer for chats /
 *    routines / recipes (the existing /activity/execution viewer the
 *    classic feed uses).
 *  - PRD-315 4.1: a day's runs of one routine or Playbook are one row that
 *    opens to show each of them (activity/run-groups.ts).
 *
 * No speculative Pause / Replay / Open-in-books / Columns buttons — those
 * weren't wired anywhere.
 */

import { useEffect, useMemo, useState } from 'react'
import { useRouter } from 'next/navigation'
import { Rows, Table2 } from 'lucide-react'
import { useIsMobile } from '@/hooks/use-mobile'
import { useActivityFeed, type ActivityFeedItem } from '@/hooks/use-activity-api'
import { feedItemHref } from '@/lib/ticket-links'
import { ActivityNotLoaded } from '@/components/activity/activity-not-loaded'
import { groupRuns } from '@/components/activity/run-groups'
import { useOpenGroups } from '@/components/activity/use-open-groups'
import { ActivityCards } from './activity-cards'
import { ActivityTable } from './activity-table'
import { useAddressStatus } from './use-address-status'

type Density = 'cards' | 'table'

// PRD-292 §4.7: the feed's `task` rows are board tickets (services/activity_service.py), so the pill says Tickets.
const TYPE_FILTERS: { key: string; label: string }[] = [
  { key: 'all', label: 'All' },
  { key: 'routine', label: 'Routines' },
  { key: 'task', label: 'Tickets' },
  { key: 'mission', label: 'Missions' },
  { key: 'chat', label: 'Chats' },
  { key: 'recipe', label: 'Playbooks' },
]

/** The one status this stream's filter offers (the Errors pill): `?status=failed` starts it on (PRD-292 §4.8). */
const FAILED = 'failed'
const OFFERED_STATUSES: readonly string[] = [FAILED]

export function ActivityTab({ period = '1d' }: { period?: string } = {}) {
  const router = useRouter()
  // The table is a four-column ledger, so it is desktop-only (PRD-246
  // US-002): on a phone the stream is always cards and the toggle is not
  // offered rather than offering a view that cannot be read at 390px.
  const isPhone = useIsMobile()
  const [preferred, setPreferred] = useState<Density>('cards')
  const density: Density = isPhone ? 'cards' : preferred
  const [typeFilter, setTypeFilter] = useState<string>('all')
  const addressStatus = useAddressStatus(OFFERED_STATUSES)
  const [errorsOnly, setErrorsOnly] = useState(addressStatus === FAILED)
  // The address can change while Activity stays mounted (the Errors card clicked on Activity, Back, Forward).
  useEffect(() => setErrorsOnly(addressStatus === FAILED), [addressStatus])

  const filters = {
    ...(typeFilter !== 'all' ? { types: [typeFilter] } : {}),
    ...(errorsOnly ? { status: FAILED } : {}),
    period,
    limit: 100,
  }
  const { data, isLoading, isError, refetch } = useActivityFeed(filters)
  const items = data?.items ?? []
  const totalShown = items.length
  // PRD-315 4.1: a day's runs of one routine or Playbook are one row. The counts stay counts of runs.
  const groups = useOpenGroups()
  const cut = (data?.total ?? totalShown) > totalShown
  const entries = useMemo(() => groupRuns(data?.items ?? [], { newer: false, older: cut }), [data, cut])

  // Unfiltered fetch just to power the filter-pill counts.
  const { data: allData } = useActivityFeed({ period, limit: 100 }) // backend caps limit at 100
  const counts = useMemo(() => {
    const all = allData?.items ?? items
    const errs = all.filter((i) => i.status === FAILED).length
    const byType = TYPE_FILTERS.reduce<Record<string, number>>((acc, f) => {
      acc[f.key] = f.key === 'all' ? all.length : all.filter((i) => i.type === f.key).length
      return acc
    }, {})
    return { errs, byType }
  }, [allData, items])

  const handleRowClick = (item: ActivityFeedItem) => {
    const href = feedItemHref(item)
    if (href) router.push(href as any)
  }

  return (
    <>
      <div className="cc-toolbar">
        {!isPhone && (
          <div className="cc-seg" role="group" aria-label="Density">
            <button
              type="button"
              className={density === 'cards' ? 'on' : ''}
              onClick={() => setPreferred('cards')}
            >
              <Rows style={{ width: 11, height: 11 }} /> Cards
            </button>
            <button
              type="button"
              className={density === 'table' ? 'on' : ''}
              onClick={() => setPreferred('table')}
            >
              <Table2 style={{ width: 11, height: 11 }} /> Table
            </button>
          </div>
        )}

        <div style={{ display: 'inline-flex', gap: 4, flexWrap: 'wrap' }}>
          {TYPE_FILTERS.map((f) => {
            const c = counts.byType[f.key] ?? 0
            const on = typeFilter === f.key
            return (
              <button
                key={f.key}
                type="button"
                className={`cc-filter-pill${on ? ' on' : ''}`}
                onClick={() => setTypeFilter(f.key)}
              >
                {f.label}
                <span className="ct">{c}</span>
              </button>
            )
          })}
          <button
            type="button"
            className={`cc-filter-pill err${errorsOnly ? ' on' : ''}`}
            onClick={() => setErrorsOnly((v) => !v)}
            title="Toggle errors-only filter"
          >
            Errors
            <span className="ct">{counts.errs}</span>
          </button>
        </div>
      </div>

      <div className="cc-panel cc-panel-floor">
        <div className="cc-panel-head">
          <span className="t">Live stream</span>
          <span className="meta">
            · {cut ? `the newest ${totalShown}` : `${totalShown} shown`} · updates every minute
          </span>
          <span
            style={{
              marginLeft: 12,
              display: 'inline-flex',
              gap: 4,
              alignItems: 'center',
              fontFamily: 'var(--font-geist-mono, monospace)',
              fontSize: 10,
              color: 'hsl(82 50% 22%)',
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: '50%',
                background: 'hsl(82 50% 22%)',
              }}
            />
            LIVE
          </span>
        </div>

        <div style={{ flex: 1, minHeight: 0, overflow: 'auto' }}>
          {isLoading ? (
            <div className="cc-panel-empty">Loading activity…</div>
          ) : isError && !data ? (
            <ActivityNotLoaded onRetry={() => void refetch()} />
          ) : items.length === 0 ? (
            <div className="cc-panel-empty">
              No events in this window. Adjust the filter or wait for more
              activity.
            </div>
          ) : density === 'cards' ? (
            <ActivityCards entries={entries} groups={groups} onOpen={handleRowClick} />
          ) : (
            <ActivityTable entries={entries} groups={groups} onOpen={handleRowClick} />
          )}
        </div>
      </div>
    </>
  )
}
