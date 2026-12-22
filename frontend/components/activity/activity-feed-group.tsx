'use client'

/**
 * PRD-315 4.1: Classic's Activity list. A day's runs of one routine or Playbook are one row, which opens to show
 * each run; its failed runs are drawn under it even while it is closed (run-groups.ts, which Studio's list uses too).
 */
import { AnimatePresence, motion } from 'framer-motion'
import { ChevronDown, ChevronRight } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { cn } from '@/lib/utils'

import { FeedRow, FeedRowBadges } from './activity-feed-row'
import { getStatusBg, getStatusIcon } from './activity-feed-status'
import { failedWords, runsUnder, runsWords, type FeedEntry, type RunGroup } from './run-groups'
import type { OpenGroups } from './use-open-groups'

interface FeedGroupRowProps {
  readonly group: RunGroup
  readonly index: number
  readonly open: boolean
  readonly onToggle: () => void
}

/** A day's repeats: the newest run's outcome, how many there were and how many failed. */
function FeedGroupRow({ group, index, open, onToggle }: FeedGroupRowProps) {
  const { latest } = group
  const Chevron = open ? ChevronDown : ChevronRight
  const failed = failedWords(group)
  return (
    <motion.div
      className="glass-card card-glow hover:border-primary/20 transition-all duration-300"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.3, delay: index * 0.05 }}
      layout
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={onToggle}
        data-testid="activity-group"
        className="flex w-full items-center gap-4 rounded-[inherit] p-4 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <div className={cn('flex items-center justify-center w-10 h-10 rounded-lg shrink-0', getStatusBg(latest.status))}>
          {getStatusIcon(latest.status)}
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1 flex-wrap">
            <span className="font-semibold text-sm sm:text-base truncate">{latest.name}</span>
            <FeedRowBadges item={latest} />
            {failed && <Badge className="text-xs shrink-0 bg-destructive/20 text-destructive border-destructive/30">{failed}</Badge>}
          </div>
          <div className="text-xs text-muted-foreground">{runsWords(group)}</div>
        </div>
        <Chevron className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      </button>
    </motion.div>
  )
}

export interface FeedListProps {
  readonly entries: readonly FeedEntry[]
  readonly groups: OpenGroups
  /** The rows that arrived since the first load: they slide in. */
  readonly newIds: ReadonlySet<string>
  readonly onView: (item: ActivityFeedItem) => void
}

export function FeedList({ entries, groups, newIds, onView }: FeedListProps) {
  const run = (item: ActivityFeedItem, index: number, inGroup: boolean) => (
    <FeedRow key={item.id} item={item} index={index} isNew={newIds.has(item.id)} inGroup={inGroup} onView={onView} />
  )
  return (
    <div className="space-y-3">
      <AnimatePresence mode="popLayout">
        {entries.flatMap((entry, index) => {
          if (entry.kind === 'single') return [run(entry.item, index, false)]
          const open = groups.isOpen(entry.key)
          return [
            <FeedGroupRow key={entry.key} group={entry} index={index} open={open} onToggle={() => groups.toggle(entry.key)} />,
            ...runsUnder(entry, open).map((item) => run(item, index, true)),
          ]
        })}
      </AnimatePresence>
    </div>
  )
}
