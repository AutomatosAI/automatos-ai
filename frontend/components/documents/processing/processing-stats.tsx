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

/** The figures the queue answers with. One it does not send is left out, never drawn as a zero. */
function statsOf(queue: QueueStatus | null, processing: number): Stat[] {
  const always: Stat[] = [
    { label: 'Processed Today', value: String(queue?.total_processed_today ?? 0), icon: CheckCircle, tone: 'text-success' },
    { label: 'Currently Processing', value: String(processing), icon: Zap, tone: 'text-info' },
    { label: 'Avg Time', value: `${queue?.average_processing_time ?? 0}s`, icon: Clock, tone: 'text-agent' },
    { label: 'Success Rate', value: `${queue?.success_rate ?? 0}%`, icon: BarChart3, tone: 'text-warning' },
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
