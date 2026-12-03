'use client'

/**
 * PRD-291 §4.3 — the loaded Heartbeat settings, editable. Mounted only once the config read answered, so
 * the part it registers can never save defaults over stored settings. The page's Save runs the part:
 * `PUT /api/heartbeat/agents/{id}/config`, as the popup's own button did.
 */
import { useCallback, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { useDraftPart } from '../../draft/draft-registry'
import {
  ActiveHoursField, AutoActField, EnableField, IntervalField, PromptField, ReportToField, WebhookField,
} from './heartbeat-fields'
import type { HeartbeatChange } from './heartbeat-fields'
import { heartbeatPayload, sameHeartbeat, withHeartbeatField } from './heartbeat-model'
import type { HeartbeatConfig, HeartbeatResult } from './heartbeat-model'
import { LastResult } from './last-result'
import { RunNow } from './run-now'
import { useRunHeartbeat } from './use-run-heartbeat'

export const HEARTBEAT_PART_ID = 'heartbeat'

interface EditorProps {
  readonly agentId: number
  readonly loaded: HeartbeatConfig
  readonly last: HeartbeatResult | null
  readonly onResult: (result: HeartbeatResult) => void
}

export function HeartbeatEditor({ agentId, loaded, last, onResult }: EditorProps) {
  const [saved, setSaved] = useState(loaded)
  const [draft, setDraft] = useState(loaded)
  const dirty = !sameHeartbeat(draft, saved)
  useDraftPart({
    id: HEARTBEAT_PART_ID,
    tab: 'heartbeat',
    label: 'Heartbeat',
    dirty,
    save: async () => {
      const body = heartbeatPayload(draft, saved)
      await apiClient.put(`/api/heartbeat/agents/${agentId}/config`, body)
      setSaved(draft)
    },
    discard: () => setDraft(saved),
  })
  const change: HeartbeatChange = useCallback(
    (key, value) => setDraft((prev) => withHeartbeatField(prev, key, value)),
    [],
  )
  const runner = useRunHeartbeat(agentId, onResult)
  return (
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
          <RunNow runner={runner} unsaved={dirty} />
        </>
      )}
      <LastResult result={last} />
    </div>
  )
}
