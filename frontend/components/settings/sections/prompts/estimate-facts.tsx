'use client'

/**
 * PRD-294 §4.5, D13 — what a test run would take, from `estimateTestRun`: the cases, the model calls, the cost
 * (or, with no earlier run to go by, the server's sentence why there is none) and the models. A run that cannot
 * start says the server's sentence instead.
 */
import type { UseQueryResult } from '@tanstack/react-query'

import type { ApiHttpError } from '@/lib/api-client'
import type { PromptTestEstimate } from '@/lib/api/system-prompts'

import {
  ESTIMATE_CALLS, ESTIMATE_CASES, ESTIMATE_COST, ESTIMATE_FAILED, ESTIMATE_JUDGE, ESTIMATE_LOADING, ESTIMATE_ROUTE,
  NO_COST_YET, callsWords, routeWords,
} from './copy'
import { costWords, refusalSentence } from './prompt-model'

function Fact({ label, value }: { readonly label: string; readonly value: string }) {
  return (
    <div className="flex justify-between gap-4 py-1.5">
      <dt className="text-[13px] text-muted-foreground">{label}</dt>
      <dd className="m-0 text-right text-[13px] font-medium text-foreground">{value}</dd>
    </div>
  )
}

function Figures({ estimate }: { readonly estimate: PromptTestEstimate }) {
  const cost = estimate.estimated_cost === null ? NO_COST_YET : costWords(estimate.estimated_cost)
  return (
    <div className="flex flex-col gap-2" data-testid="test-estimate">
      <dl className="m-0 flex flex-col divide-y divide-border/60">
        <Fact label={ESTIMATE_CASES} value={String(estimate.cases)} />
        <Fact label={ESTIMATE_CALLS} value={callsWords(estimate.answer_calls, estimate.judge_calls, estimate.model_calls)} />
        <Fact label={ESTIMATE_COST} value={cost} />
        <Fact label={ESTIMATE_ROUTE} value={routeWords(estimate.route)} />
        <Fact label={ESTIMATE_JUDGE} value={routeWords(estimate.judge_route)} />
      </dl>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{estimate.basis}</p>
    </div>
  )
}

export function EstimateFacts({ estimate }: { readonly estimate: UseQueryResult<PromptTestEstimate, ApiHttpError> }) {
  if (estimate.data) return <Figures estimate={estimate.data} />
  if (estimate.isError) {
    return (
      <p role="alert" className="m-0 text-[13px] text-destructive" data-testid="test-estimate-refused">
        {refusalSentence(estimate.error) ?? ESTIMATE_FAILED}
      </p>
    )
  }
  return <p className="m-0 text-[13px] text-muted-foreground">{ESTIMATE_LOADING}</p>
}
