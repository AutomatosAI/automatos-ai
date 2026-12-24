'use client'

/**
 * PRD-291 §4.3 — the loaded Heartbeat settings, editable. Mounted only once the config read answered, so
 * the part it registers can never save defaults over stored settings. The page's Save runs the part:
 * `PUT /api/heartbeat/agents/{id}/config`, as the popup's own button did.
 *
 * §4.9a: the fields are the main column, in the tab's card; Run now (while the heartbeat is on) and the last
 * result are the side column. The draft, the part and the runner live here, above both columns, so Run now
 * still knows when there are unsaved changes. With neither Run now (off) nor a last result the side is
 * `null`; `TabColumns` keeps the card mounted either way, so turning the heartbeat on or off keeps the
 * switch, and the person's focus on it.
 */
import { useCallback, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { TabColumns } from '@/components/shared/page/columns'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import {
  ActiveHoursField, AutoActField, EnableField, IntervalField, PromptField, ReportToField, WebhookField,
} from './heartbeat-fields'
import type { HeartbeatChange } from './heartbeat-fields'
import { HeartbeatCard } from './heartbeat-layout'
import { sameHeartbeat, withHeartbeatField } from './heartbeat-model'
import type { HeartbeatConfig, HeartbeatResult } from './heartbeat-model'
import { LastResult } from './last-result'
import { RunNow } from './run-now'
import { useRunHeartbeat } from './use-run-heartbeat'

export const HEARTBEAT_PART_ID = 'heartbeat'

interface EditorProps {
  readonly agentId: number
  readonly loaded: HeartbeatConfig
  readonly last: HeartbeatResult | null
  /** A run finished: its result is stored and can be read. */
  readonly onRan: () => void
}

export function HeartbeatEditor({ agentId, loaded, last, onRan }: EditorProps) {
  const [saved, setSaved] = useState(loaded)
  const [draft, setDraft] = useState(loaded)
  const dirty = !sameHeartbeat(draft, saved)
  useDraftPart({
    id: HEARTBEAT_PART_ID,
    area: 'heartbeat',
    label: 'Heartbeat',
    dirty,
    save: async () => {
      await apiClient.put(`/api/heartbeat/agents/${agentId}/config`, draft)
      setSaved(draft)
    },
    discard: () => setDraft(saved),
  })
  const change: HeartbeatChange = useCallback(
    (key, value) => setDraft((prev) => withHeartbeatField(prev, key, value)),
    [],
  )
  const runner = useRunHeartbeat(agentId, onRan)
  const fields = (
    <HeartbeatCard>
      <div className="space-y-6" data-testid="heartbeat-editor">
        <EnableField draft={draft} onChange={change} />
        {draft.enabled && (
          <>
            <IntervalField draft={draft} stored={saved.interval_minutes} onChange={change} />
            <ActiveHoursField draft={draft} onChange={change} />
            <PromptField draft={draft} onChange={change} />
            <AutoActField draft={draft} onChange={change} />
            <ReportToField draft={draft} onChange={change} />
            <WebhookField draft={draft} onChange={change} />
          </>
        )}
      </div>
    </HeartbeatCard>
  )
  const side = draft.enabled || last !== null ? (
    <>
      {draft.enabled && <RunNow runner={runner} unsaved={dirty} />}
      <LastResult result={last} />
    </>
  ) : null
  return <TabColumns main={fields} side={side} />
}
