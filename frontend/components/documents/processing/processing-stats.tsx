'use client'

import type { LucideIcon } from 'lucide-react'
import { BarChart3, Brain, CheckCircle, Clock, Zap } from 'lucide-react'

import { Card, CardContent } from '@/components/ui/card'
import type { QueueStatus } from '@/hooks/use-processing-queue-api'

interface Stat {
  readonly label: string
  readonly value: string
  readonly icon: LucideIcon
  readonly tone: string
}

const NOT_READ = '—'

/** A figure with its unit, or a dash when the queue did not send it (PRD-315 3.5: never a zero). */
function figure(value: number | null | undefined, unit = ''): string {
  return value === null || value === undefined ? NOT_READ : `${value}${unit}`
}

/** The figures the queue answers with. Multimodal items are left out when it does not send them. */
function statsOf(queue: QueueStatus | null, processing: number): Stat[] {
  const always: Stat[] = [
    { label: 'Processed Today', value: figure(queue?.total_processed_today), icon: CheckCircle, tone: 'text-success' },
    { label: 'Currently Processing', value: String(processing), icon: Zap, tone: 'text-info' },
    { label: 'Avg Time', value: figure(queue?.average_processing_time, 's'), icon: Clock, tone: 'text-agent' },
    { label: 'Success Rate', value: figure(queue?.success_rate, '%'), icon: BarChart3, tone: 'text-warning' },
  ]
  const multimodal = queue?.multimodal_items_extracted
  if (multimodal === undefined) return always
  return [...always, { label: 'Multimodal Items', value: String(multimodal), icon: Brain, tone: 'text-agent' }]
}

/** The row of figures above the lists. */
export function ProcessingStats({ queue, processing }: { readonly queue: QueueStatus | null; readonly processing: number }) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
      {statsOf(queue, processing).map(({ label, value, icon: Icon, tone }) => (
        <Card key={label} className="glass-card">
          <CardContent className="p-6">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-medium text-muted-foreground">{label}</p>
                <p className="text-2xl font-bold">{value}</p>
              </div>
              <div className="w-10 h-10 rounded-lg bg-secondary/50 flex items-center justify-center">
                <Icon className={`w-5 h-5 ${tone}`} />
              </div>
            </div>
          </CardContent>
        </Card>
      ))}
    </div>
  )
}
