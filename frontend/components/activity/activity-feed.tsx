'use client'

import { useState, useMemo, useCallback, useRef, useEffect } from 'react'
import {
  Activity,
  RefreshCw,
  ChefHat,
  Rocket,
  Loader2,
  MessageCircle,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { useRouter } from 'next/navigation'
import { Button } from '@/components/ui/button'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { useActivityFeed } from '@/hooks/use-activity-api'
import type { ActivityFeedFilters, ActivityFeedItem } from '@/hooks/use-activity-api'
import { ExecutionDetail } from './execution-detail'
import { FeedList } from './activity-feed-group'
import { ActivityNotLoaded } from './activity-not-loaded'
import { STATUS_OPTIONS } from './activity-feed-status'
import { groupRuns } from './run-groups'
import { useOpenGroups } from './use-open-groups'
import { feedItemHref } from '@/lib/ticket-links'
import { useAddressStatus } from '@/components/command-center/use-address-status'
import { cn } from '@/lib/utils'

/** Row types that open inline (ExecutionDetail) instead of navigating away. */
const INLINE_TYPES: ReadonlySet<string> = new Set(['routine', 'recipe'])

// ─── Filter Chip Config ─────────────────────────────────

// PRD-292 §4.1 (D1): Classic's Activity section is this stream. What only the old History tab did is kept here:
// the Cancelled and Partial statuses, and pages that reach every run in the period. Missions stays "(soon)": the
// feed (services/activity_service.py get_feed) serves no mission items, so that filter would always be empty.
const TYPE_CHIPS = [
  { value: 'chat', label: 'Chats', icon: MessageCircle },
  { value: 'routine', label: 'Routines', icon: RefreshCw },
  { value: 'recipe', label: 'Playbooks', icon: ChefHat },
  { value: 'mission', label: 'Missions', icon: Rocket, comingSoon: true },
] as const

/** One page of the stream (the feed answers at most 100 a request, api/activity.py). */
const PAGE_SIZE = 20

/** Every status the filter offers: `?status=` starts the stream on one of them (PRD-292 §4.8). */
const OFFERED_STATUSES: readonly string[] = STATUS_OPTIONS.map((opt) => opt.value)

// ─── Component ──────────────────────────────────────────

interface ActivityFeedProps {
  period?: string
}

/**
 * The Classic Command Center's Activity section (PRD-292 §4.1): one stream of chats, routines, Playbook runs,
 * Missions and Tasks, filtered by kind and status, a page at a time. A row opens the thing itself; a routine, a
 * Playbook run, or a row with nowhere to go, opens here (ExecutionDetail: Re-run, Edit, the live run). An old link to one Playbook run (`?openExecution=`)
 * is sent to the live run viewer before the page draws (lib/command-center/sections.ts openExecutionHref).
 */
export function ActivityFeed({ period = '1d' }: ActivityFeedProps) {
  const router = useRouter()
  const [activeTypes, setActiveTypes] = useState<string[]>([])
  const addressStatus = useAddressStatus(OFFERED_STATUSES)
  const [statusFilter, setStatusFilter] = useState(addressStatus ?? 'all')
  const [page, setPage] = useState(0)
  // The address can change while Activity stays mounted (the Errors card clicked on Activity, Back, Forward).
  useEffect(() => {
    setStatusFilter(addressStatus ?? 'all')
    setPage(0)
  }, [addressStatus])
  // A new period is a new list: start again at its first page.
  useEffect(() => setPage(0), [period])
  const [selectedItem, setSelectedItem] = useState<ActivityFeedItem | null>(null)

  const filters = useMemo<ActivityFeedFilters>(
    () => ({
      types: activeTypes.length > 0 ? activeTypes : undefined,
      status: statusFilter !== 'all' ? statusFilter : null,
      period,
      limit: PAGE_SIZE,
      offset: page * PAGE_SIZE,
    }),
    [activeTypes, statusFilter, period, page]
  )

  const { data, isLoading, isFetching, isError, refetch } = useActivityFeed(filters)

  const items = data?.items ?? []
  const total = data?.total ?? 0

  const newItemIds = useNewItemIds(items)
  // PRD-315 4.1: a day's runs of one routine or Playbook, on this page, are one row. The page and its total count runs.
  const groups = useOpenGroups()
  const cut = { newer: page > 0, older: total > page * PAGE_SIZE + items.length }
  const entries = groupRuns(items, cut)

  const toggleType = useCallback((type: string) => {
    setActiveTypes((prev) => {
      if (type === '__all__') return []
      // Exclusive selection: clicking active chip deselects, clicking another selects only that one
      return prev.length === 1 && prev[0] === type ? [] : [type]
    })
    setPage(0)
  }, [])

  const handleStatusChange = useCallback((value: string) => {
    setStatusFilter(value)
    setPage(0)
  }, [])

  const handleViewItem = useCallback((item: ActivityFeedItem) => {
    // A row opens the thing itself: the chat, the ticket, the Mission (PRD-252 R1).
    // Routines and Playbook runs open inline in ExecutionDetail, which keeps what the
    // old History tab offered: Re-run, Edit, and a link to the live run (PRD-292 §4.1).
    const href = INLINE_TYPES.has(item.type) ? null : feedItemHref(item)
    if (href) router.push(href as any)
    else setSelectedItem(item)
  }, [router])

  const handleCloseDetail = useCallback(() => {
    setSelectedItem(null)
  }, [])

  // ─── Execution Detail Drill-Down ──────────────────

  if (selectedItem) {
    return <ExecutionDetail item={selectedItem} onClose={handleCloseDetail} />
  }

  // ─── The read failed ────────────────────────────

  if (isError && !data) {
    return (
      <div className="space-y-4">
        <FilterBar
          activeTypes={activeTypes}
          statusFilter={statusFilter}
          onToggleType={toggleType}
          onStatusChange={handleStatusChange}
          isFetching={isFetching}
        />
        <ActivityNotLoaded onRetry={() => void refetch()} />
      </div>
    )
  }

  // ─── Empty State ────────────────────────────────

  if (!isLoading && items.length === 0) {
    return (
      <div className="space-y-4">
        <FilterBar
          activeTypes={activeTypes}
          statusFilter={statusFilter}
          onToggleType={toggleType}
          onStatusChange={handleStatusChange}
          isFetching={isFetching}
        />
        <FeedEmpty />
      </div>
    )
  }

  // ─── Loading State ──────────────────────────────

  if (isLoading) {
    return (
      <div className="space-y-4">
        <FilterBar
          activeTypes={activeTypes}
          statusFilter={statusFilter}
          onToggleType={toggleType}
          onStatusChange={handleStatusChange}
          isFetching={false}
        />
        <FeedSkeleton />
      </div>
    )
  }

  // ─── Feed List ──────────────────────────────────

  return (
    <div className="space-y-4">
      <FilterBar
        activeTypes={activeTypes}
        statusFilter={statusFilter}
        onToggleType={toggleType}
        onStatusChange={handleStatusChange}
        isFetching={isFetching}
      />

      <FeedList entries={entries} groups={groups} newIds={newItemIds} onView={handleViewItem} />

      {(cut.newer || cut.older) && <FeedPager page={page} shown={items.length} more={cut.older} onPage={setPage} />}
    </div>
  )
}

// ─── Pager (the old History tab's: every run in the period is reachable) ──

interface FeedPagerProps {
  page: number
  /** How many rows this page holds. */
  shown: number
  /** There are older rows than these. */
  more: boolean
  onPage: (update: (page: number) => number) => void
}

/** Which rows these are, never how many there are in all: the feed says only whether there are more. */
function FeedPager({ page, shown, more, onPage }: FeedPagerProps) {
  const before = page * PAGE_SIZE
  return (
    <div className="flex items-center justify-between text-xs text-muted-foreground">
      <span>{`${before + 1} to ${before + shown}, newest first`}</span>
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          disabled={page === 0}
          onClick={() => onPage((p) => Math.max(0, p - 1))}
          className="h-7 w-7 p-0"
          aria-label="Previous page"
        >
          <ChevronLeft className="w-4 h-4" />
        </Button>
        <span>Page {page + 1}</span>
        <Button
          variant="outline"
          size="sm"
          disabled={!more}
          onClick={() => onPage((p) => p + 1)}
          className="h-7 w-7 p-0"
          aria-label="Next page"
        >
          <ChevronRight className="w-4 h-4" />
        </Button>
      </div>
    </div>
  )
}

// ─── Feed state, split out of ActivityFeed ──────────────

/** Ids that arrived by polling after the first load (they slide in). */
function useNewItemIds(items: ActivityFeedItem[]): Set<string> {
  const knownIds = useRef<Set<string>>(new Set())
  const isInitialLoad = useRef(true)

  const newItemIds = useMemo(() => {
    if (isInitialLoad.current || items.length === 0) return new Set<string>()
    const result = new Set<string>()
    for (const item of items) {
      if (!knownIds.current.has(item.id)) result.add(item.id)
    }
    return result
  }, [items])

  useEffect(() => {
    if (items.length > 0) {
      for (const item of items) {
        knownIds.current.add(item.id)
      }
      isInitialLoad.current = false
    }
  }, [items])

  return newItemIds
}

function FeedEmpty() {
  return (
    <div className="glass-card p-12 text-center text-muted-foreground">
      <Activity className="w-12 h-12 mx-auto mb-3 opacity-30" />
      <p className="font-medium">No activity yet</p>
      <p className="text-sm mt-1 max-w-sm mx-auto">
        Create a routine or run a Playbook to see your workforce in action
      </p>
    </div>
  )
}

function FeedSkeleton() {
  return (
    <div className="space-y-3">
      {Array.from({ length: 5 }).map((_, i) => (
        <div key={i} className="glass-card p-4 animate-pulse">
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 rounded-lg bg-secondary/30" />
            <div className="flex-1 space-y-2">
              <div className="h-4 bg-secondary/30 rounded w-1/3" />
              <div className="h-3 bg-secondary/20 rounded w-1/4" />
            </div>
          </div>
        </div>
      ))}
    </div>
  )
}

// ─── Filter Bar ──────────────────────────────────────────

interface FilterBarProps {
  activeTypes: string[]
  statusFilter: string
  onToggleType: (type: string) => void
  onStatusChange: (value: string) => void
  isFetching: boolean
}

function FilterBar({
  activeTypes,
  statusFilter,
  onToggleType,
  onStatusChange,
  isFetching,
}: FilterBarProps) {
  return (
    <div className="flex items-center gap-2 overflow-x-auto pb-1 scrollbar-thin -mx-1 px-1">
      {/* Type chips */}
      <Button
        variant={activeTypes.length === 0 ? 'secondary' : 'ghost'}
        size="sm"
        onClick={() => onToggleType('__all__')}
        className={cn(
          'text-xs min-h-[44px] sm:min-h-0 sm:h-7 shrink-0',
          activeTypes.length === 0 && 'bg-secondary/80'
        )}
      >
        All
      </Button>

      {TYPE_CHIPS.map((chip) => {
        const isActive = activeTypes.includes(chip.value)
        const Icon = chip.icon
        const isDisabled = 'comingSoon' in chip && chip.comingSoon
        return (
          <Button
            key={chip.value}
            variant={isActive ? 'secondary' : 'ghost'}
            size="sm"
            onClick={() => !isDisabled && onToggleType(chip.value)}
            disabled={isDisabled}
            className={cn(
              'text-xs min-h-[44px] sm:min-h-0 sm:h-7 shrink-0 gap-1.5',
              isActive && 'bg-secondary/80',
              isDisabled && 'opacity-40 cursor-not-allowed'
            )}
          >
            <Icon className="w-3.5 h-3.5" />
            <span className="hidden xs:inline">
              {chip.label}{isDisabled ? ' (soon)' : ''}
            </span>
          </Button>
        )
      })}

      {/* Divider */}
      <div className="w-px h-5 bg-border/50 shrink-0 mx-1" />

      {/* Status dropdown */}
      <Select value={statusFilter} onValueChange={onStatusChange}>
        <SelectTrigger aria-label="Filter by status" className="w-[140px] min-h-[44px] sm:min-h-0 sm:h-7 text-xs bg-secondary/50 shrink-0">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {STATUS_OPTIONS.map((opt) => (
            <SelectItem key={opt.value} value={opt.value} className="text-xs">
              {opt.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      {/* Fetching indicator */}
      {isFetching && (
        <Loader2 className="w-3.5 h-3.5 text-muted-foreground animate-spin shrink-0" />
      )}
    </div>
  )
}
