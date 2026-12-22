'use client'

import { FigureLine, type Figure } from '@/components/shared/figure-line'
import type { QueueStatus } from '@/hooks/use-processing-queue-api'

export const PROCESSING_FIGURES_LABEL = 'Processing figures'

const NOT_READ = '—'

/** A figure with its unit, or a dash when the queue did not send it (PRD-315 3.5: never a zero). */
function figure(value: number | null | undefined, unit = ''): string {
  return value === null || value === undefined ? NOT_READ : `${value.toLocaleString()}${unit}`
}

/** The figures the queue answers with. What was found besides text is left out when it does not send it. */
function figuresOf(queue: QueueStatus | null, processing: number): Figure[] {
  const always: Figure[] = [
    { value: figure(queue?.total_processed_today), words: 'processed today' },
    { value: figure(processing), words: 'being processed' },
    { value: figure(queue?.average_processing_time, 's'), words: 'average time' },
    { value: figure(queue?.success_rate, '%'), words: 'success rate' },
  ]
  const multimodal = queue?.multimodal_items_extracted
  if (multimodal === undefined) return always
  return [...always, { value: figure(multimodal), words: 'tables, images and formulas found' }]
}

/** The line of figures above the lists (PRD-315 6.10). How many failed is on the Failed list's own chip. */
export function ProcessingStats({ queue, processing }: { readonly queue: QueueStatus | null; readonly processing: number }) {
  return <FigureLine label={PROCESSING_FIGURES_LABEL} figures={figuresOf(queue, processing)} />
}
