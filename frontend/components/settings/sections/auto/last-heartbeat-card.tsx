'use client'

/**
 * PRD-293 US-404, US-107, D28 — the side column's last heartbeat, for owners and admins only: the newest result
 * of the heartbeat history (`GET /api/heartbeat/orchestrator/history?limit=1`, answering `{results, total}`) and
 * Run now (`POST /api/heartbeat/orchestrator/run`, 20 a minute). A run that is refused says why (its limit's
 * sentence); any other failure says it did not run. The section mounts this card only for a person who may
 * change Auto, so a reader's page never asks for the history.
 */
import { useQueryClient } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { SideCard } from '@/components/settings/parts/section-frame'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { orchestratorHeartbeatKeys, useOrchestratorHeartbeatHistory } from '@/hooks/use-heartbeats-api'
import type { OrchestratorHeartbeatResult } from '@/hooks/use-heartbeats-api'
import { apiClient } from '@/lib/api-client'
import {
  DID_NOT_PASS, HEARTBEAT_NOT_READ, LAST_HEARTBEAT, NO_DETAILS, NO_HEARTBEAT_YET, PASSED, RUNNING, RUN_NEEDS_SWITCH,
  RUN_NOW, RUN_NOW_FAILED, momentLine, tokensUsedLine,
} from './copy'

const RUN_PATH = '/api/heartbeat/orchestrator/run'
const LAST_ONE = 1
const SUCCESS = 'success'
const ANALYSIS_CHECK = 'llm_analysis'
const LINE_CLASS = 'm-0 text-[12.5px] leading-normal text-muted-foreground'

/** What the run found: the model's analysis, else the first finding. */
function detailOf(result: OrchestratorHeartbeatResult): string {
  const findings = Array.isArray(result.findings) ? result.findings : []
  return findings.find((finding) => finding.check === ANALYSIS_CHECK)?.detail || findings[0]?.detail || NO_DETAILS
}

function LastResult({ result }: { readonly result: OrchestratorHeartbeatResult }) {
  const when = result.created_at ? momentLine(result.created_at) : null
  return (
    <div className="flex flex-col gap-1" data-testid="last-heartbeat-result">
      <p className="m-0 text-[13.5px] font-medium text-foreground">{result.status === SUCCESS ? PASSED : DID_NOT_PASS}</p>
      {when && <p className={LINE_CLASS}>{when}</p>}
      {result.tokens_used > 0 && <p className={LINE_CLASS}>{tokensUsedLine(result.tokens_used)}</p>}
      <p className={`${LINE_CLASS} whitespace-pre-wrap`}>{detailOf(result)}</p>
    </div>
  )
}

function useRunNow() {
  const client = useQueryClient()
  const run = useInstantSave()
  const start = () => run.run(async () => {
    await apiClient.request(RUN_PATH, { method: 'POST' })
    void client.invalidateQueries({ queryKey: orchestratorHeartbeatKeys.history(LAST_ONE) })
  }, RUN_NOW_FAILED)
  return { run, start }
}

export function LastHeartbeatCard({ heartbeatOn }: { readonly heartbeatOn: boolean }) {
  const history = useOrchestratorHeartbeatHistory(LAST_ONE)
  const { run, start } = useRunNow()
  const last = history.data?.results?.[0]
  return (
    <SideCard title={LAST_HEARTBEAT} testId="last-heartbeat">
      {last && <LastResult result={last} />}
      {!last && history.isError && <p role="alert" className={LINE_CLASS}>{HEARTBEAT_NOT_READ}</p>}
      {!last && history.data !== undefined && <p className={LINE_CLASS}>{NO_HEARTBEAT_YET}</p>}
      {heartbeatOn ? (
        <div className="flex">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={run.phase === 'saving'} onClick={() => { void start() }}>
            {run.phase === 'saving' ? RUNNING : RUN_NOW}
          </Button>
        </div>
      ) : <p className={LINE_CLASS}>{RUN_NEEDS_SWITCH}</p>}
      <RefusedLine save={run} />
    </SideCard>
  )
}
