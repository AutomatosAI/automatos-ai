'use client'

/**
 * MissionsBody — the toolbar + view body for the Studio Missions queue, inside
 * the Assignments hub flip-tab. Keeps view/filter/search state local.
 */

import { useMemo, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { useUser } from '@/lib/auth-hooks'
import { Target } from 'lucide-react'

import { useIsMobile } from '@/hooks/use-mobile'
import { useMissions } from '@/hooks/use-missions-api'
import { RowStatusLabel } from '@/components/proactive/row-status'
import { missionRetryTarget } from '@/components/proactive/use-row-retry'
import { ErrorState } from '@/components/shared/error-state'
import { displayStateLabel } from '@/lib/proactive/display-state'
import { needsYouFirst } from '@/lib/proactive/row-status'
import type { MissionResponse, RunState } from '@/types/missions'

import { MissionCard } from './mission-card'
import { MissionGroupsView } from './mission-groups-view'
import { MissionOwner, missionOwner } from './mission-owner'
import { MissionsToolbar, type ChipKey, type View } from './missions-toolbar'
import { LIST_DID_NOT_LOAD, ListEmpty } from './list-empty'

const STATE_TONE: Record<RunState, 'ok' | 'err' | 'warn' | 'info' | 'run' | 'muted'> = {
  pending: 'muted',
  planning: 'info',
  replanning: 'info',
  awaiting_approval: 'warn',
  running: 'run',
  paused: 'info',
  verifying: 'info',
  awaiting_human: 'warn',
  completed: 'ok',
  failed: 'err',
  cancelled: 'muted',
}

const STATE_LABEL: Record<RunState, string> = {
  pending: 'PENDING',
  planning: 'PLANNING',
  replanning: 'REPLANNING',
  awaiting_approval: 'NEEDS APPROVAL',
  running: 'RUNNING',
  paused: 'PAUSED',
  verifying: 'VERIFYING',
  awaiting_human: 'NEEDS YOU',
  completed: 'COMPLETED',
  failed: 'FAILED',
  cancelled: 'CANCELLED',
}

/** The table's owner column; a longer name is cut inside it. */
const OWNER_COLUMN_PX = 140

function shortId(id: string) {
  const t = id.replace(/-/g, '').toUpperCase()
  return t.length > 6 ? t.slice(0, 6) : t
}

function fmtTokens(n: number) {
  if (!n) return '0'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

interface MissionsBodyProps {
  /** Limit the queries — smaller fetch when embedded in the hub. */
  limit?: number
  /** Opens the new Mission form: the button on the card a workspace with no Missions sees. */
  onCreate?: () => void
}

export function MissionsBody({ limit = 100, onCreate }: MissionsBodyProps) {
  const router = useRouter()
  const searchParams = useSearchParams()
  const { user } = useUser()

  const stateParam = (searchParams?.get('state') as RunState | null) ?? null

  // The Table view is a seven-column ledger (`.mis-row` at its desktop
  // widths) — desktop-only, like the Command Centre's activity table. On a
  // phone it is not offered and a stored Table choice reads as Grouped,
  // whose rows have their own two-line compact form (PRD-246 US-004).
  const isPhone = useIsMobile()
  const [preferred, setPreferred] = useState<View>('grouped')
  const view: View = isPhone && preferred === 'table' ? 'grouped' : preferred
  const [chip, setChip] = useState<ChipKey>(stateParam === 'failed' ? 'failed' : 'all')
  const [search, setSearch] = useState('')

  const { data: missionData, isLoading, isError, refetch } = useMissions({ limit })

  const allMissions = missionData?.missions ?? []
  const userKey = user?.id || user?.primaryEmailAddress?.emailAddress || ''

  const counts = useMemo(() => {
    const failed = allMissions.filter((m) => m.state === 'failed').length
    const mine = userKey
      ? allMissions.filter((m) => m.created_by === userKey).length
      : 0
    const auto = allMissions.filter(
      (m) => (m.created_by || '').toLowerCase() === 'auto',
    ).length
    return { all: allMissions.length, mine, auto, failed }
  }, [allMissions, userKey])

  const filtered = useMemo(() => {
    let list = allMissions
    if (chip === 'mine' && userKey) list = list.filter((m) => m.created_by === userKey)
    else if (chip === 'auto') list = list.filter((m) => (m.created_by || '').toLowerCase() === 'auto')
    else if (chip === 'failed') list = list.filter((m) => m.state === 'failed')

    if (search.trim()) {
      const q = search.trim().toLowerCase()
      list = list.filter(
        (m) =>
          m.goal.toLowerCase().includes(q) ||
          m.id.toLowerCase().includes(q) ||
          (m.created_by || '').toLowerCase().includes(q) ||
          missionOwner(m).toLowerCase().includes(q),
      )
    }
    return list
  }, [allMissions, chip, search, userKey])

  // The person asked for some Missions, so no group may hide one (PRD-315 6.8).
  const wanted = search.trim().toLowerCase()
  const narrowedBy = chip === 'all' && wanted === '' ? null : `${chip} ${wanted}`

  const handleOpen = (id: string) => router.push(`/missions/${id}` as any)

  return (
    <>
      <MissionsToolbar
        view={view} onView={setPreferred} withTable={!isPhone}
        chip={chip} onChip={setChip} counts={counts}
        search={search} onSearch={setSearch}
      />

      {/* Body: as tall as what it holds, so the page's room for the Ask Auto button comes after the last row. */}
      <div style={{ flex: '1 0 auto' }}>
        {isLoading ? (
          <div
            className="pg-panel"
            style={{
              padding: 24,
              textAlign: 'center',
              color: 'var(--fg-3)',
              fontFamily: 'var(--font-geist-mono, monospace)',
              fontSize: 12,
            }}
          >
            Loading missions…
          </div>
        ) : isError && !missionData ? (
          <ErrorState title="Missions did not load" description={LIST_DID_NOT_LOAD} onRetry={() => void refetch()} />
        ) : allMissions.length === 0 ? (
          <ListEmpty
            icon={Target}
            title="No missions yet"
            description="Give Auto a goal. It plans the steps, picks the agents and brings back the result."
            actionLabel="New mission"
            onAction={onCreate}
          />
        ) : filtered.length === 0 ? (
          <div
            className="pg-panel"
            style={{
              padding: 24,
              textAlign: 'center',
              color: 'var(--fg-3)',
              fontFamily: 'var(--font-geist-mono, monospace)',
              fontSize: 12,
            }}
          >
            No missions match this filter.
          </div>
        ) : view === 'grouped' ? (
          <MissionGroupsView missions={filtered} narrowedBy={narrowedBy} onOpen={handleOpen} />
        ) : view === 'cards' ? (
          /* A class, not an inline grid: a media query cannot override an
             inline style, and this goes 1-up on a phone (PRD-246 US-004). */
          <div className="mis-cards">
            {filtered.map((m) => (
              <MissionCard key={m.id} mission={m} onOpen={handleOpen} />
            ))}
          </div>
        ) : (
          <TableView missions={filtered} onOpen={handleOpen} />
        )}
        <ListedOf listed={allMissions.length} total={missionData?.total} />
      </div>
    </>
  )
}

/** The list holds the newest Missions only: says so when the workspace has more, so no group's count reads as the whole. */
function ListedOf({ listed, total = listed }: { listed: number; total?: number }) {
  if (total <= listed) return null
  return (
    <p role="status" className="m-0 py-3 text-center text-sm text-muted-foreground">
      Showing the newest {listed.toLocaleString()} of {total.toLocaleString()} Missions. The search and the filters look through these.
    </p>
  )
}

function TableView({
  missions,
  onOpen,
}: {
  missions: MissionResponse[]
  onOpen: (id: string) => void
}) {
  return (
    <div className="pg-panel" style={{ padding: 0 }}>
      <table className="act-table">
        <thead>
          <tr>
            <th style={{ width: 90 }}>ID</th>
            <th>Mission</th>
            {/* PRD-268 US-W04: the status, its next step and Try again */}
            <th style={{ width: 240 }}>Status</th>
            <th style={{ width: OWNER_COLUMN_PX }}>Created by</th>
            <th style={{ width: 110, textAlign: 'right' }}>Tokens</th>
            <th style={{ width: 110 }}>Updated</th>
          </tr>
        </thead>
        <tbody>
          {needsYouFirst(missions).map((m) => (
            <MissionTableRow key={m.id} mission={m} onOpen={onOpen} />
          ))}
        </tbody>
      </table>
    </div>
  )
}

function MissionTableRow({
  mission: m,
  onOpen,
}: {
  mission: MissionResponse
  onOpen: (id: string) => void
}) {
  return (
    <tr
      onClick={(e) => {
        if (
          (e.target as HTMLElement).closest('button, a, input, select, textarea, [role="button"], [role="menuitem"]') ||
          window.getSelection()?.toString()
        ) {
          return
        }
        onOpen(m.id)
      }}
    >
      <td className="mono">
        <span style={{ color: 'hsl(var(--accent))', fontWeight: 700 }}>
          {shortId(m.id)}
        </span>
      </td>
      <td>
        <button
          type="button"
          onClick={() => onOpen(m.id)}
          className="nm block text-left rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
          style={{
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
            maxWidth: 480,
          }}
        >
          {m.goal}
        </button>
      </td>
      <td>
        <MissionStatusCell mission={m} />
      </td>
      <td>
        <MissionOwner mission={m} className="ag" style={{ display: 'block', maxWidth: OWNER_COLUMN_PX }} />
      </td>
      <td className="mono" style={{ textAlign: 'right' }}>
        {fmtTokens(m.tokens_used)}
      </td>
      <td className="mono" style={{ color: 'var(--fg-3)' }}>
        {m.updated_at
          ? new Date(m.updated_at).toLocaleDateString('en-GB', {
              day: '2-digit',
              month: 'short',
            })
          : '—'}
      </td>
    </tr>
  )
}

/**
 * PRD-268 US-W04: a Mission's status in the words every surface uses (glyph, word, ▸ next step, Try again) when the
 * server says where it stands; otherwise its run state, as the table showed it before.
 */
function MissionStatusCell({ mission }: { mission: MissionResponse }) {
  if (displayStateLabel(mission.display_state) !== null) {
    return <RowStatusLabel row={mission} target={missionRetryTarget(mission)} title={mission.goal} />
  }
  return <span className={`studio-pill ${STATE_TONE[mission.state]}`}>● {STATE_LABEL[mission.state]}</span>
}
