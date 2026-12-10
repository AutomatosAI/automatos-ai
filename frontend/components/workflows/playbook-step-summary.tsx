'use client'

import { Bot } from 'lucide-react'
import { ReviewGateLine } from './review-gate/review-gate-line'
import type { ReviewGate } from './review-gate/types'

/** A stored Playbook step, as the Playbook view reads it. */
export interface PlaybookStepSummaryStep {
  order?: number
  prompt_template?: string
  agent_id?: number | string | null
  error_handling?: string
  review_gate?: ReviewGate | null
}

/** One step in the Playbook view's step list: what it asks, its agent, its error handling and its review gate. */
export function PlaybookStepSummary({ step }: { step: PlaybookStepSummaryStep }) {
  return (
    <div className="flex items-start gap-3 bg-secondary/30 rounded-lg p-4 border border-border/30">
      <div className="w-8 h-8 rounded-full bg-primary/20 border border-primary/30 flex items-center justify-center shrink-0 text-sm font-bold text-primary">
        {step.order}
      </div>
      <div className="flex-1 min-w-0">
        <div className="text-sm font-medium text-foreground mb-1">{step.prompt_template || `Step ${step.order}`}</div>
        {step.agent_id && (
          <div className="text-xs text-muted-foreground flex items-center gap-1">
            <Bot className="w-3 h-3" />
            <span>Agent ID: {step.agent_id}</span>
          </div>
        )}
        {step.error_handling && (
          <div className="text-xs text-muted-foreground mt-1">
            Error handling: {step.error_handling}
          </div>
        )}
        <ReviewGateLine gate={step.review_gate} className="mt-1" />
      </div>
    </div>
  )
}
