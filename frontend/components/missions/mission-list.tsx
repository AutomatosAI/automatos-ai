'use client'

import { useState } from 'react'
import { Target, Search, Plus, RefreshCw } from 'lucide-react'
import { motion, useReducedMotion } from 'framer-motion'
import { ErrorState } from '@/components/shared/error-state'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import { MissionCard } from './mission-card'
import { CreateMissionModal } from './create-mission-modal'
import { useMissionRows, type MissionRows } from './use-mission-rows'
import { cn } from '@/lib/utils'
import { useWorkspace } from '@/components/workspace-provider'
import type { RunState } from '@/types/missions'
import { needsYouFirst } from '@/lib/proactive/row-status'

// ── Filter config ─────────────────────────────────────────────

type FilterKey = 'all' | 'active' | 'paused' | 'needs_review' | 'completed'

const FILTERS: { value: FilterKey; label: string; states?: RunState[] }[] = [
  { value: 'all', label: 'All' },
  { value: 'active', label: 'Active', states: ['running', 'planning', 'replanning', 'verifying'] },
  { value: 'paused', label: 'Paused', states: ['paused'] },
  { value: 'needs_review', label: 'Needs Review', states: ['awaiting_approval', 'awaiting_human'] },
  { value: 'completed', label: 'Completed', states: ['completed', 'failed', 'cancelled'] },
]

// ── Component ─────────────────────────────────────────────────

interface MissionListProps {
  /** Optional override for the empty-state action buttons (used by Assignments page). */
  emptyAction?: React.ReactNode
}

export function MissionList({ emptyAction }: MissionListProps = {}) {
  const { canEdit } = useWorkspace()
  const prefersReducedMotion = useReducedMotion()
  const [activeFilter, setActiveFilter] = useState<FilterKey>('all')
  const [search, setSearch] = useState('')
  const [showCreateModal, setShowCreateModal] = useState(false)

  const rows = useMissionRows(FILTERS.find((f) => f.value === activeFilter)?.states, search)
  const { missions, failed, refetch } = rows
  const waiting = rows.loading || (rows.searchingOlder && missions.length === 0)

  return (
    <div className="space-y-4">
      {/* Filter bar */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3">
        <div className="flex items-center gap-1 p-1 rounded-lg bg-secondary/30">
          {FILTERS.map((f) => (
            <button
              key={f.value}
              onClick={() => setActiveFilter(f.value)}
              className={cn(
                'px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer',
                activeFilter === f.value
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground hover:bg-secondary/50',
              )}
            >
              {f.label}
            </button>
          ))}
        </div>

        <div className="relative flex-1 w-full sm:max-w-xs">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 z-10 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
          <Input
            placeholder="Search missions..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-8 h-8 text-sm bg-secondary/20"
          />
        </div>

        <div className="ml-auto flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            className="shrink-0"
            onClick={refetch}
          >
            <RefreshCw className="w-3.5 h-3.5 mr-1.5" />
            <span className="hidden sm:inline">Refresh</span>
          </Button>
          <Button
            size="sm"
            className="shrink-0"
            onClick={() => setShowCreateModal(true)}
            disabled={!canEdit}
            title={canEdit ? undefined : 'Viewers have read-only access'}
          >
            <Plus className="w-3.5 h-3.5 mr-1.5" />
            New Mission
          </Button>
        </div>
      </div>

      {/* Loading state */}
      {waiting && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {Array.from({ length: 3 }).map((_, i) => (
            <Skeleton key={i} className="h-48 rounded-xl" />
          ))}
        </div>
      )}

      {/* Mission grid */}
      {missions.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {needsYouFirst(missions).map((mission, i) => (
            <MissionCard key={mission.id} mission={mission} index={i} />
          ))}
        </div>
      )}

      {!waiting && <MoreMissions rows={rows} />}

      {failed && (
        <ErrorState
          title="Missions did not load"
          description="Nothing was changed. Check your connection, then try again."
          onRetry={refetch}
        />
      )}

      {/* Empty state */}
      {!waiting && !failed && missions.length === 0 && (
        <motion.div
          initial={prefersReducedMotion ? false : { opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4 }}
          className="glass-card p-8 md:p-12 max-w-lg mx-auto text-center space-y-4"
        >
          <Target className="w-10 h-10 mx-auto text-muted-foreground/30" />

          <div>
            <h3 className="text-lg font-semibold">
              {search || activeFilter !== 'all' ? 'No missions match' : 'No missions yet'}
            </h3>
            <p className="text-sm text-muted-foreground mt-1 max-w-sm mx-auto">
              {search || activeFilter !== 'all'
                ? 'Try adjusting your filters or search.'
                : 'Missions are multi-agent goals that your AI workforce decomposes into tasks, executes, and verifies. Start one from the chat.'}
            </p>
          </div>

          {!search && activeFilter === 'all' && (emptyAction ?? (
            <div className="flex items-center gap-3">
              <Button
                variant="outline"
                className="border-primary/30 hover:border-primary/50"
                onClick={() => setShowCreateModal(true)}
                disabled={!canEdit}
                title={canEdit ? undefined : 'Viewers have read-only access'}
              >
                <Target className="w-4 h-4 mr-2" />
                New Mission
              </Button>
            </div>
          ))}
        </motion.div>
      )}

      <CreateMissionModal open={showCreateModal} onOpenChange={setShowCreateModal} />
    </div>
  )
}

/** Below the cards: how many of the Missions they are and the button for the next ones, or that a search still reads. */
function MoreMissions({ rows }: { rows: MissionRows }) {
  if (!rows.hasMore && !rows.searchingOlder) return null
  return (
    <div className="flex flex-col items-center gap-2 pt-2">
      <p role="status" className="text-sm text-muted-foreground">
        {rows.searchingOlder
          ? 'Searching the older Missions…'
          : `${rows.missions.length.toLocaleString()} of ${rows.total.toLocaleString()} shown`}
      </p>
      {rows.hasMore && (
        <Button variant="outline" size="sm" onClick={rows.showMore} disabled={rows.loadingMore}>
          {rows.loadingMore ? 'Loading…' : 'Show more'}
        </Button>
      )}
    </div>
  )
}
