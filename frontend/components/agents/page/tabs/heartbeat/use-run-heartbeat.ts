'use client'

/** PRD-290 §4.3 — Run now: `POST /api/heartbeat/agents/{id}/run`; it runs on the saved settings. */
import { useCallback, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { RUN_DONE, RUN_FAILED } from './heartbeat-copy'
import { heartbeatResultOf } from './heartbeat-model'
import type { HeartbeatResult } from './heartbeat-model'

export interface RunHeartbeat {
  readonly running: boolean
  readonly failed: boolean
  run(): Promise<void>
}

export function useRunHeartbeat(agentId: number, onResult: (result: HeartbeatResult) => void): RunHeartbeat {
  const [running, setRunning] = useState(false)
  const [failed, setFailed] = useState(false)
  const run = useCallback(async () => {
    setRunning(true)
    setFailed(false)
    try {
      const result = await apiClient.post<unknown>(`/api/heartbeat/agents/${agentId}/run`)
      const parsed = heartbeatResultOf(result)
      if (parsed) onResult(parsed)
      toast.success(RUN_DONE)
    } catch (error) {
      console.error('Failed to run heartbeat:', error)
      setFailed(true)
      toast.error(RUN_FAILED)
    } finally {
      setRunning(false)
    }
  }, [agentId, onResult])
  return { running, failed, run }
}
