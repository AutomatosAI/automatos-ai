'use client'

import { useState, useMemo, useCallback, useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Activity,
  RefreshCw,
  ChefHat,
  Rocket,
  Loader2,
  CheckCircle,
  AlertTriangle,
  Clock,
  Zap,
  Eye,
  MessageCircle,
  CheckSquare,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { useRouter } from 'next/navigation'
import { formatDistanceToNow } from 'date-fns'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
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
import { feedItemHref } from '@/lib/ticket-links'
import { boardStatusWord } from './board-status-word'
import { numberedTitle } from './board/ticket-kind'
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

const STATUS_OPTIONS = [
  { value: 'all', label: 'All Statuses' },
  { value: 'running', label: 'Working' },
  { value: 'completed', label: 'Done' },
  { value: 'failed', label: 'Needs Attention' },
  { value: 'pending', label: 'Upcoming' },
  { value: 'cancelled', label: 'Cancelled' },
  { value: 'paused', label: 'Partial' },
] as const

/** One page of the stream (the feed answers at most 100 a request, api/activity.py). */
const PAGE_SIZE = 20

// ─── Status Helpers ─────────────────────────────────────

function getStatusIcon(status: string) {
  switch (status) {
    case 'completed':
      return <CheckCircle className="w-5 h-5 text-success" />
    case 'failed':
      return <AlertTriangle className="w-5 h-5 text-destructive" />
    case 'running':
      return <Activity className="w-5 h-5 text-info animate-pulse" />
    default:
      return <Clock className="w-5 h-5 text-muted-foreground" />
  }
}

function getStatusBg(status: string) {
  switch (status) {
    case 'completed':
      return 'bg-success/20'
    case 'failed':
      return 'bg-destructive/20'
    case 'running':
      return 'bg-info/20'
    default:
      return 'bg-secondary/50'
  }
}

/** PRD-292 §4.7: a status in the filter's own words (Done, Needs Attention, Working…), never "cooked" or "burnt". */
function statusWord(status: string): string {
  return STATUS_OPTIONS.find((opt) => opt.value === status)?.label ?? status
}

function getStatusBadge(status: string) {
  const label = statusWord(status)
  switch (status) {
    case 'completed':
      return { label, className: 'bg-success/20 text-success border-success/30' }
    case 'failed':
      return { label, className: 'bg-destructive/20 text-destructive border-destructive/30' }
    case 'running':
      return { label, className: 'bg-info/20 text-info border-info/30' }
    default:
      return { label, className: 'bg-secondary/50 text-muted-foreground border-border/30' }
  }
}

/** Every status the filter offers: `?status=` starts the stream on one of them (PRD-292 §4.8). */
const OFFERED_STATUSES: readonly string[] = STATUS_OPTIONS.map((opt) => opt.value)

function formatTimestamp(dateStr: string | null) {
  if (!dateStr) return ''
  try {
    return formatDistanceToNow(new Date(dateStr), { addSuffix: true })
  } catch {
    return ''
  }
}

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

  const { data, isLoading, isFetching } = useActivityFeed(filters)

  const items = data?.items ?? []
  const total = data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))

  const newItemIds = useNewItemIds(items)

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

      <div className="space-y-3">
        <AnimatePresence mode="popLayout">
          {items.map((item, index) => (
            <FeedRow
              key={item.id}
              item={item}
              index={index}
              isNew={newItemIds.has(item.id)}
              onView={handleViewItem}
            />
          ))}
        </AnimatePresence>
      </div>

      {total > PAGE_SIZE && <FeedPager page={page} totalPages={totalPages} total={total} onPage={setPage} />}
    </div>
  )
}

// ─── Pager (the old History tab's: every run in the period is reachable) ──

interface FeedPagerProps {
  page: number
  totalPages: number
  total: number
  onPage: (update: (page: number) => number) => void
}

function FeedPager({ page, totalPages, total, onPage }: FeedPagerProps) {
  return (
    <div className="flex items-center justify-between text-xs text-muted-foreground">
      <span>
        {total} {total === 1 ? 'run' : 'runs'} total
      </span>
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
        <span>
          Page {page + 1} of {totalPages}
        </span>
        <Button
          variant="outline"
          size="sm"
          disabled={page + 1 >= totalPages}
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

/** The row's kind and stage. PRD-252 R5: a ticket's stage reads in the board's words. */
function FeedRowBadges({ item }: { item: ActivityFeedItem }) {
  const statusBadge = getStatusBadge(item.status)
  return (
    <>
      {item.type === 'chat' && (
        <Badge className="text-xs bg-info/20 text-info/80 border-info/30 shrink-0">
          <MessageCircle className="w-3 h-3 mr-1" />
          Chat
        </Badge>
      )}
      {item.type === 'routine' && (
        <Badge className="text-xs bg-agent/20 text-agent/80 border-agent/30 shrink-0">
          <RefreshCw className="w-3 h-3 mr-1" />
          Routine
        </Badge>
      )}
      {item.type === 'recipe' && (
        <Badge className="text-xs bg-primary/20 text-primary border-primary/30 shrink-0">
          <Zap className="w-3 h-3 mr-1" />
          Playbook
        </Badge>
      )}
      {item.type === 'mission' && (
        <Badge className="text-xs bg-cyan-500/20 text-cyan-300 border-cyan-500/30 shrink-0">
          <Rocket className="w-3 h-3 mr-1" />
          Mission
        </Badge>
      )}
      {item.type === 'task' && (
        <Badge className="text-xs bg-purple-500/20 text-purple-300 border-purple-500/30 shrink-0">
          <CheckSquare className="w-3 h-3 mr-1" />
          Task
        </Badge>
      )}
      <Badge className={cn('text-xs shrink-0', statusBadge.className)}>
        {boardStatusWord(item) ?? statusBadge.label}
      </Badge>
    </>
  )
}

/** Time, steps, tokens and duration (hidden on mobile). */
function FeedRowMetrics({ item }: { item: ActivityFeedItem }) {
  const isRecipe = item.type === 'recipe'
  const isRoutine = item.type === 'routine'
  return (
    <div className="hidden lg:flex items-center gap-6 text-sm shrink-0">
      {item.started_at && (
        <div className="text-left max-w-[200px]">
          <div className="flex items-center gap-1 text-xs text-muted-foreground">
            <Clock className="w-3 h-3" />
            <span>{formatTimestamp(item.started_at)}</span>
          </div>
        </div>
      )}

      {isRecipe && item.step_progress && (
        <div className="text-center">
          <p className="text-muted-foreground text-xs">Steps</p>
          <p className="font-medium">{item.step_progress.total}</p>
        </div>
      )}

      {/* Tokens for recipes */}
      {isRecipe && item.total_tokens != null && item.total_tokens > 0 && (
        <div className="text-center">
          <p className="text-muted-foreground text-xs">Tokens</p>
          <p className="font-medium">{item.total_tokens.toLocaleString()}</p>
        </div>
      )}

      {/* Tokens for routines */}
      {isRoutine && item.tokens_used != null && item.tokens_used > 0 && (
        <div className="text-center">
          <p className="text-muted-foreground text-xs">Tokens</p>
          <p className="font-medium">{item.tokens_used.toLocaleString()}</p>
        </div>
      )}

      {/* Duration for recipes */}
      {isRecipe && item.total_duration_ms != null && item.total_duration_ms > 0 && (
        <div className="text-center">
          <p className="text-muted-foreground text-xs">Duration</p>
          <p className="font-medium">{(item.total_duration_ms / 1000).toFixed(1)}s</p>
        </div>
      )}

      {/* Duration fallback from duration_seconds */}
      {!isRecipe && item.duration_seconds != null && item.duration_seconds > 0 && (
        <div className="text-center">
          <p className="text-muted-foreground text-xs">Duration</p>
          <p className="font-medium">{item.duration_seconds.toFixed(1)}s</p>
        </div>
      )}
    </div>
  )
}

// ─── Feed Row (Cooking-Style Slim Row) ──────────────────

interface FeedRowProps {
  item: ActivityFeedItem
  index: number
  isNew: boolean
  onView: (item: ActivityFeedItem) => void
}

function FeedRow({ item, index, isNew, onView }: FeedRowProps) {
  const isRecipe = item.type === 'recipe'

  return (
    <motion.div
      className="glass-card card-glow p-4 hover:border-primary/20 transition-all duration-300 cursor-pointer"
      initial={{ opacity: 0, x: isNew ? -20 : 0 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 20 }}
      transition={{ duration: 0.3, delay: index * 0.05 }}
      layout
      onClick={() => onView(item)}
    >
      <div className="flex items-center gap-4">
        {/* Status Indicator */}
        <div className={cn('flex items-center justify-center w-10 h-10 rounded-lg shrink-0', getStatusBg(item.status))}>
          {getStatusIcon(item.status)}
        </div>

        {/* Info */}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1 flex-wrap">
            <h4 className="font-semibold text-sm sm:text-base truncate">{numberedTitle(item.number, item.name)}</h4>
            <FeedRowBadges item={item} />
          </div>

          {/* Sub-line: step progress or summary */}
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            {isRecipe && item.step_progress ? (
              <>
                <span>Step {item.step_progress.current} of {item.step_progress.total}</span>
                {item.error_message && (
                  <span className="text-destructive truncate max-w-[200px]">{item.error_message}</span>
                )}
              </>
            ) : (
              <span className="truncate max-w-[300px]">{item.summary}</span>
            )}
          </div>

          {/* Agent pills */}
          {item.agents && item.agents.length > 0 && (
            <div className="flex gap-2 flex-wrap mt-1.5">
              {item.agents.map((agent, agentIdx) => (
                <div
                  key={agent.id ?? agentIdx}
                  className={cn(
                    'flex items-center gap-1 text-xs px-2 py-0.5 rounded-md',
                    item.status === 'completed'
                      ? 'bg-success/10 text-success'
                      : item.status === 'failed'
                        ? 'bg-destructive/10 text-destructive'
                        : item.status === 'running'
                          ? 'bg-info/10 text-info'
                          : 'bg-secondary/50 text-muted-foreground'
                  )}
                >
                  {item.status === 'completed' ? (
                    <CheckCircle className="w-3 h-3" />
                  ) : item.status === 'failed' ? (
                    <AlertTriangle className="w-3 h-3" />
                  ) : item.status === 'running' ? (
                    <Activity className="w-3 h-3 animate-pulse" />
                  ) : (
                    <Clock className="w-3 h-3" />
                  )}
                  <span>{agent.name}</span>
                  {item.duration_seconds != null && item.duration_seconds > 0 && (
                    <span className="opacity-60">({item.duration_seconds.toFixed(1)}s)</span>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Recipe step agent pills (from step_progress) */}
          {isRecipe && item.step_progress?.steps && item.step_progress.steps.length > 0 && item.agents.length === 0 && (
            <div className="flex gap-2 flex-wrap mt-1.5">
              {item.step_progress.steps.map((step, stepIdx) => (
                <div
                  key={stepIdx}
                  className={cn(
                    'flex items-center gap-1 text-xs px-2 py-0.5 rounded-md',
                    step.status === 'completed'
                      ? 'bg-success/10 text-success'
                      : step.status === 'failed'
                        ? 'bg-destructive/10 text-destructive'
                        : step.status === 'running'
                          ? 'bg-info/10 text-info'
                          : 'bg-secondary/50 text-muted-foreground'
                  )}
                >
                  {step.status === 'completed' ? (
                    <CheckCircle className="w-3 h-3" />
                  ) : step.status === 'failed' ? (
                    <AlertTriangle className="w-3 h-3" />
                  ) : step.status === 'running' ? (
                    <Activity className="w-3 h-3 animate-pulse" />
                  ) : (
                    <Clock className="w-3 h-3" />
                  )}
                  <span>{step.name}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <FeedRowMetrics item={item} />

        {/* View button */}
        <Button
          size="sm"
          variant="outline"
          className="shrink-0"
          onClick={(e) => {
            e.stopPropagation()
            onView(item)
          }}
        >
          <Eye className="w-4 h-4" />
          <span className="hidden xl:inline ml-1">View</span>
        </Button>
      </div>
    </motion.div>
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
