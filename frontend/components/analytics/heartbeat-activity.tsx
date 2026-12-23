'use client'

import Link from 'next/link'
import { Activity } from 'lucide-react'

import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { EmptyState } from '@/components/shared/empty-state'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import type { HeartbeatEvent } from '@/hooks/unified-analytics/overview'
import { useHeartbeatActivity } from '@/hooks/use-unified-analytics'
import { DELETED_AGENT_NAME } from '@/lib/analytics-usage'
import { settingsSectionHref } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'
import { FiguresFailed } from './read-failed'

/** The switch of Auto's heartbeat, in Settings. */
const HEARTBEAT_SETTINGS_HREF = settingsSectionHref('auto', {
  hash: settingAnchor(WORKSPACE_CATEGORY, 'orchestrator.heartbeat.enabled'),
})
const READ_EVENTS = 25
const SHOWN_GROUPS = 5
const UNNAMED: Readonly<Record<string, string>> = { agent: DELETED_AGENT_NAME }
const KIND_WORDS: Readonly<Record<string, string>> = { agent: 'Agent', orchestrator: 'Workspace' }

interface HeartbeatGroup {
  readonly key: string
  readonly kind: string
  readonly name: string
  readonly count: number
  readonly lastAt: string
  readonly allOk: boolean
}

/** Who ran, by name: never the number or the workspace's id (PRD-315 2.7). */
function nameOf(event: HeartbeatEvent): string {
  return event.source_name || UNNAMED[event.source_type] || 'This workspace'
}

/** Runs in a row of the same agent as one line, so one busy agent does not fill the card. */
export function heartbeatGroups(events: readonly HeartbeatEvent[]): HeartbeatGroup[] {
  return events.slice(0, READ_EVENTS).reduce<HeartbeatGroup[]>((groups, event) => {
    const key = `${event.source_type}::${event.source_id}`
    const last = groups[groups.length - 1]
    const ok = event.status === 'success'
    if (last?.key === key) {
      return [...groups.slice(0, -1), { ...last, count: last.count + 1, lastAt: event.created_at, allOk: last.allOk && ok }]
    }
    const kind = KIND_WORDS[event.source_type] ?? event.source_type
    return [...groups, { key, kind, name: nameOf(event), count: 1, lastAt: event.created_at, allOk: ok }]
  }, [])
}

type Heartbeats = NonNullable<ReturnType<typeof useHeartbeatActivity>['data']>

function HeartbeatTiles({ heartbeats }: { readonly heartbeats: Heartbeats }) {
  const tiles = [
    { label: 'Today', value: heartbeats.total },
    { label: 'Successes', value: heartbeats.successes, accent: heartbeats.successes > 0 ? 'text-green-400' : '' },
    { label: 'Errors', value: heartbeats.errors, accent: heartbeats.errors > 0 ? 'text-red-400' : 'text-muted-foreground' },
    { label: 'Tokens', value: heartbeats.tokens.toLocaleString() },
  ]
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      {tiles.map((tile) => (
        <div key={tile.label} className="rounded-xl px-4 py-3 bg-muted/30 border border-border/40">
          <p className={cn('text-xl font-semibold tabular-nums', tile.accent)}>{tile.value}</p>
          <p className="text-xs text-muted-foreground mt-0.5">{tile.label}</p>
        </div>
      ))}
    </div>
  )
}

function HeartbeatRow({ group }: { readonly group: HeartbeatGroup }) {
  const dot = group.allOk ? 'bg-green-500 ring-green-500/10' : 'bg-red-500 ring-red-500/10'
  return (
    <li className="flex items-center gap-3 text-sm py-2 border-t border-border/30 first:border-t-0">
      <span className={cn('h-2 w-2 rounded-full shrink-0 ring-4', dot)} aria-hidden="true" />
      <span className="text-muted-foreground text-xs uppercase tracking-wide">{group.kind}</span>
      <span className="flex-1 truncate font-medium" title={group.name}>{group.name}</span>
      {group.count > 1 && (
        <span className="text-[11px] px-2 py-0.5 rounded-full bg-secondary/40 border border-border/40 text-muted-foreground">
          {group.count} runs
        </span>
      )}
      <span className="text-xs text-muted-foreground tabular-nums shrink-0">
        {new Date(group.lastAt).toLocaleTimeString()}
      </span>
    </li>
  )
}

function HeartbeatBody() {
  const { data, isLoading, refetch } = useHeartbeatActivity(true)
  if (isLoading) return <Skeleton className="h-16 w-full rounded-xl" />
  if (!data) return <FiguresFailed what="Heartbeat figures" onRetry={() => { void refetch() }} />
  if (data.total === 0 && data.recent.length === 0) {
    return (
      <EmptyState
        icon={Activity}
        title="No heartbeats today or yesterday"
        description="With a heartbeat, Auto checks on your agents and tickets by itself. Switch it on to see its runs here."
        action={<Button size="sm" asChild><Link href={HEARTBEAT_SETTINGS_HREF}>Set up a heartbeat</Link></Button>}
      />
    )
  }
  return (
    <>
      <HeartbeatTiles heartbeats={data} />
      {data.recent.length > 0 && (
        <ul className="mt-4 space-y-1.5">
          {heartbeatGroups(data.recent).slice(0, SHOWN_GROUPS).map((group) => (
            <HeartbeatRow key={group.key + group.lastAt} group={group} />
          ))}
        </ul>
      )}
    </>
  )
}

/** Heartbeats of the last two days (PRD-55). Drawn for a super admin only: the route answers nobody else. */
export function HeartbeatActivity() {
  return (
    <Card className="border-border/40 bg-card/50 backdrop-blur-sm">
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><Activity className="h-5 w-5" aria-hidden="true" /> Heartbeat Activity</CardTitle>
      </CardHeader>
      <CardContent><HeartbeatBody /></CardContent>
    </Card>
  )
}
