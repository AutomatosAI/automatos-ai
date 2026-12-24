/**
 * What stands in place of an Analytics tab while its code loads. Each has the shape the tab itself draws while its
 * figures load, so nothing moves when the tab takes over.
 */
import type { ReactNode } from 'react'
import { Activity, AlertTriangle, DollarSign, Zap } from 'lucide-react'

import { StatsBar } from '@/components/shared/stats-bar'
import { Card, CardContent } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'

const FIGURES = 4
const DOCUMENT_FIGURES = 3
const PLATFORM_FIGURES = 6
const COST_FIGURES = [
  { label: 'Total Cost', value: '', icon: DollarSign, iconColor: 'text-[hsl(var(--success))]' },
  { label: 'Total Tokens', value: '', icon: Zap, iconColor: 'text-[hsl(var(--info))]' },
  { label: 'Cost per Request', value: '', icon: Activity, iconColor: 'text-[hsl(var(--agent))]' },
  { label: 'Top Spender', value: '', icon: AlertTriangle, iconColor: 'text-primary' },
]

function Loading({ children }: { readonly children: ReactNode }) {
  return <div className="space-y-6" role="status" aria-label="Loading">{children}</div>
}

function FigureCards({ count, columns }: { readonly count: number; readonly columns: string }) {
  return (
    <div className={`grid grid-cols-1 ${columns} gap-6`}>
      {Array.from({ length: count }, (_, index) => (
        <Card key={index} className="glass-card">
          <CardContent className="p-6"><Skeleton className="h-8 w-16 mb-2" /><Skeleton className="h-4 w-24" /></CardContent>
        </Card>
      ))}
    </div>
  )
}

/** Agents, and Missions. */
export function FiguresTabLoading() {
  return (
    <Loading>
      <FigureCards count={FIGURES} columns="md:grid-cols-4" />
      <Skeleton className="h-64 w-full" />
    </Loading>
  )
}

export function DocumentsTabLoading() {
  return (
    <Loading>
      <FigureCards count={DOCUMENT_FIGURES} columns="md:grid-cols-3" />
      <Skeleton className="h-64 w-full" />
    </Loading>
  )
}

export function CostsTabLoading() {
  return (
    <Loading>
      <StatsBar stats={COST_FIGURES} loading />
      <Skeleton className="h-80 w-full rounded-2xl" />
    </Loading>
  )
}

export function ToolsTabLoading() {
  return (
    <Loading>
      <FigureCards count={FIGURES} columns="md:grid-cols-4" />
      <Skeleton className="h-64 w-full" />
      <Skeleton className="h-64 w-full" />
    </Loading>
  )
}

/** Admin: the platform's figures. */
export function PlatformTabLoading() {
  return (
    <Loading>
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        {Array.from({ length: PLATFORM_FIGURES }, (_, index) => (
          <Card key={index} className="glass-card">
            <CardContent className="p-4">
              <Skeleton className="h-4 w-20 mb-3" /><Skeleton className="h-7 w-24 mb-2" /><Skeleton className="h-3 w-16" />
            </CardContent>
          </Card>
        ))}
      </div>
      <Skeleton className="h-80 w-full rounded-2xl" />
      <Skeleton className="h-64 w-full rounded-2xl" />
    </Loading>
  )
}
