'use client'

/** One row of Classic's Activity list (activity-feed.tsx): its kind and status, what it was, who ran it, its figures. */
import { formatDistanceToNow } from 'date-fns'
import { motion } from 'framer-motion'
import { CheckSquare, Clock, Eye, MessageCircle, RefreshCw, Rocket, Zap } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { cn } from '@/lib/utils'

import { PillIcon, getStatusBadge, getStatusBg, getStatusIcon, pillTint } from './activity-feed-status'
import { boardStatusWord } from './board-status-word'
import { numberedTitle } from './board/ticket-kind'
import { runTitle } from './run-groups'

function formatTimestamp(dateStr: string | null) {
  if (!dateStr) return ''
  try {
    return formatDistanceToNow(new Date(dateStr), { addSuffix: true })
  } catch {
    return ''
  }
}

/** The row's kind and stage. PRD-252 R5: a ticket's stage reads in the board's words. */
export function FeedRowBadges({ item }: { item: ActivityFeedItem }) {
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
          Ticket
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

/** A row of small pills under a name: who ran it, or the steps it has. */
function StatusPill({ status, name, seconds }: { status: string; name: string; seconds?: number | null }) {
  return (
    <div className={cn('flex items-center gap-1 text-xs px-2 py-0.5 rounded-md', pillTint(status))}>
      <PillIcon status={status} />
      <span>{name}</span>
      {seconds != null && seconds > 0 && <span className="opacity-60">({seconds.toFixed(1)}s)</span>}
    </div>
  )
}

/** The agents that ran it; for a Playbook run with none named, its steps. */
function FeedRowPills({ item }: { item: ActivityFeedItem }) {
  const agents = item.agents ?? []
  const steps = item.type === 'recipe' ? item.step_progress?.steps ?? [] : []
  if (agents.length === 0 && steps.length === 0) return null
  return (
    <div className="flex gap-2 flex-wrap mt-1.5">
      {agents.length > 0
        ? agents.map((agent, index) => (
            <StatusPill key={agent.id ?? index} status={item.status} name={agent.name} seconds={item.duration_seconds} />
          ))
        : steps.map((step, index) => <StatusPill key={index} status={step.status} name={step.name} />)}
    </div>
  )
}

/** Under the name: a Playbook run's step and what went wrong, or what the row says of itself. */
function FeedRowSubline({ item }: { item: ActivityFeedItem }) {
  return (
    <div className="flex items-center gap-2 text-xs text-muted-foreground">
      {item.type === 'recipe' && item.step_progress ? (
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
  )
}

export interface FeedRowProps {
  readonly item: ActivityFeedItem
  readonly index: number
  readonly isNew: boolean
  /** Drawn under its group's row (PRD-315 4.1): set in, and named by its time. */
  readonly inGroup?: boolean
  readonly onView: (item: ActivityFeedItem) => void
}

export function FeedRow({ item, index, isNew, inGroup = false, onView }: FeedRowProps) {
  return (
    <motion.div
      className={cn(
        'glass-card card-glow p-4 hover:border-primary/20 transition-all duration-300 cursor-pointer',
        inGroup && 'ml-4 sm:ml-10',
      )}
      data-testid="activity-run"
      initial={{ opacity: 0, x: isNew ? -20 : 0 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 20 }}
      transition={{ duration: 0.3, delay: index * 0.05 }}
      layout
      onClick={() => onView(item)}
    >
      <div className="flex items-center gap-4">
        <div className={cn('flex items-center justify-center w-10 h-10 rounded-lg shrink-0', getStatusBg(item.status))}>
          {getStatusIcon(item.status)}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1 flex-wrap">
            <h4 className="font-semibold text-sm sm:text-base truncate">
              {inGroup ? runTitle(item) : numberedTitle(item.number, item.name)}
            </h4>
            <FeedRowBadges item={item} />
          </div>
          <FeedRowSubline item={item} />
          <FeedRowPills item={item} />
        </div>

        <FeedRowMetrics item={item} />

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
