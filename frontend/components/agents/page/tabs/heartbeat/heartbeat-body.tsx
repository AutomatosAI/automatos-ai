'use client'

/** PRD-290 §4.3 — what the Heartbeat card holds: loading, failed, a viewer's read, or the editor. */
import { LoadFailed } from '../../tab-parts'
import { HeartbeatEditor } from './heartbeat-editor'
import { LOAD_FAILED, LOADING } from './heartbeat-copy'
import { HeartbeatReadView } from './heartbeat-read-view'
import { LastResult } from './last-result'
import type { HeartbeatReads } from './use-heartbeat-load'

export function HeartbeatBody({ agentId, canEdit, reads }: { agentId: number; canEdit: boolean; reads: HeartbeatReads }) {
  const { load, last, retry, setLast } = reads
  if (load.state === 'loading') return <p className="text-sm text-muted-foreground">{LOADING}</p>
  if (load.state === 'failed') return <LoadFailed message={LOAD_FAILED} onRetry={retry} testId="heartbeat-load-failed" />
  if (!canEdit) {
    return (
      <div className="space-y-6">
        <HeartbeatReadView config={load.config} />
        <LastResult result={last} />
      </div>
    )
  }
  return (
    <HeartbeatEditor
      agentId={agentId}
      loaded={load.config}
      last={last}
      onResult={setLast}
    />
  )
}
