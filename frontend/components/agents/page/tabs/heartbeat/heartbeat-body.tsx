'use client'

/**
 * PRD-291 §4.3, §4.9a — what the Heartbeat tab holds: loading or failed (drawn once, in the card, with no
 * side), a viewer's read (the settings in the card, the last result in the side), or the editor (which lays
 * out its own two columns, since Run now reads its draft).
 */
import { TabColumns } from '@/components/shared/page/columns'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { HeartbeatEditor } from './heartbeat-editor'
import { LOAD_FAILED, LOADING } from './heartbeat-copy'
import { HeartbeatCard } from './heartbeat-layout'
import { HeartbeatReadView } from './heartbeat-read-view'
import { LastResult } from './last-result'
import type { HeartbeatReads } from './use-heartbeat-load'

export function HeartbeatBody({ agentId, canEdit, reads }: { agentId: number; canEdit: boolean; reads: HeartbeatReads }) {
  const { load, last, retry, readLastAgain } = reads
  if (load.state === 'loading') {
    return <TabColumns main={<HeartbeatCard><p className="text-sm text-muted-foreground">{LOADING}</p></HeartbeatCard>} side={null} />
  }
  if (load.state === 'failed') {
    const failed = <LoadFailed message={LOAD_FAILED} onRetry={retry} testId="heartbeat-load-failed" />
    return <TabColumns main={<HeartbeatCard>{failed}</HeartbeatCard>} side={null} />
  }
  if (!canEdit) {
    return (
      <TabColumns
        main={<HeartbeatCard><HeartbeatReadView config={load.config} /></HeartbeatCard>}
        side={last ? <LastResult result={last} /> : null}
      />
    )
  }
  return (
    <HeartbeatEditor
      agentId={agentId}
      loaded={load.config}
      last={last}
      onRan={readLastAgain}
    />
  )
}
