'use client'

import { Activity, AlertTriangle, CheckCircle, Clock } from 'lucide-react'
import { stepRunsInOrder } from './review-gate/step-runs'
import { RunCount } from './review-gate/review-rounds'
import type { ReviewedStepResult } from './review-gate/types'

/** A Playbook run's step result, as far as its preview chip reads it. */
export interface RunStepChipResult extends ReviewedStepResult {
  order: number
  agent_name: string
  status: string
  duration_ms: number
}

const CHIP_TONES: Record<string, string> = {
  success: 'bg-success/10 text-success',
  failed: 'bg-destructive/10 text-destructive',
  running: 'bg-info/10 text-info',
}

function ChipIcon({ status }: { status: string }) {
  if (status === 'success') return <CheckCircle className="w-3 h-3" />
  if (status === 'failed') return <AlertTriangle className="w-3 h-3" />
  if (status === 'running') return <Activity className="w-3 h-3 animate-pulse" />
  return <Clock className="w-3 h-3" />
}

/**
 * A run card's step preview: one chip per step with its latest result. PRD-298: a step a review
 * gate sent back appears once, with how many times it ran. Results with no numeric order (very old
 * runs) are not merged: one chip each, in list order.
 */
export function RunStepChips({ results }: { results: readonly RunStepChipResult[] }) {
  if (results.length === 0) return null
  const steps = stepRunsInOrder(results)
  return (
    <div className="mt-3 pt-3 border-t border-border/30">
      <div className="flex gap-2 flex-wrap">
        {steps.map(({ latest, runs }, i) => (
          <div
            key={i}
            className={`flex items-center gap-1 text-xs px-2 py-1 rounded-md ${CHIP_TONES[latest.status] ?? 'bg-secondary/50 text-muted-foreground'}`}
          >
            <ChipIcon status={latest.status} />
            <span>{latest.agent_name}</span>
            {latest.duration_ms > 0 && (
              <span className="opacity-60">({(latest.duration_ms / 1000).toFixed(1)}s)</span>
            )}
            <RunCount runs={runs} />
          </div>
        ))}
      </div>
    </div>
  )
}
