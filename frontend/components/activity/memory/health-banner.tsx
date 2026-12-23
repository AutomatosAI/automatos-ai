'use client'

import { Activity, AlertTriangle, Shield, type LucideIcon } from 'lucide-react'

import { FigureLine, type Figure } from '@/components/shared/figure-line'
import { useMemoryHealth, type MemoryHealthResponse } from '@/hooks/use-memory-explorer-api'
import { cn } from '@/lib/utils'

const PERCENT = 100

const STATUS_COLOURS: Readonly<Record<string, string>> = {
  healthy: 'text-[hsl(var(--success))]',
  degraded: 'text-[hsl(var(--warning))]',
  unavailable: 'text-destructive',
}

const STATUS_ICONS: Readonly<Record<string, LucideIcon>> = {
  healthy: Shield,
  degraded: AlertTriangle,
  unavailable: AlertTriangle,
}

function MemoryStatus({ status }: { readonly status: string }) {
  const Icon = STATUS_ICONS[status] ?? Activity
  return (
    <span className="inline-flex items-center gap-1">
      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
      <span className="capitalize">{status}</span>
    </span>
  )
}

function memoryFigures(health: MemoryHealthResponse): Figure[] {
  // An older backend may leave it out.
  const hitRate = health.search_effectiveness?.hit_rate ?? 0
  const searches = health.search_effectiveness?.total_searches ?? 0
  const always: Figure[] = [
    { value: health.total_memories.toLocaleString(), words: health.total_memories === 1 ? 'memory' : 'memories' },
    { value: <MemoryStatus status={health.health_status} />, words: 'status', tone: STATUS_COLOURS[health.health_status] },
    { value: `${Math.round(hitRate * PERCENT)}%`, words: 'hit rate' },
    { value: searches.toLocaleString(), words: searches === 1 ? 'search' : 'searches' },
  ]
  if (!health.newest_memory) return always
  const newest = new Date(health.newest_memory).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })
  return [...always, { value: newest, words: 'is the newest' }]
}

/** Memory's figures in one line (PRD-315 6.10), and under it why memory is not working when it is not. */
export function HealthBanner() {
  const { data: health } = useMemoryHealth()
  if (!health) return null
  return (
    <div className="space-y-2">
      <FigureLine label="Memory figures" figures={memoryFigures(health)} />
      {/* Why memory is not working (no embeddings key, memory off, the store down), from /health. */}
      {health.reason && (
        <p role="status" className={cn('text-xs', STATUS_COLOURS[health.health_status])}>
          {health.reason}
        </p>
      )}
    </div>
  )
}
