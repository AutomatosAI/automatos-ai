'use client'

import { useEffect, useRef } from 'react'

import type { ChatStatus } from '@/lib/chat/chat-status'
import { useWorkspace } from '@/components/workspace-provider'

const FINISHED_STAGES: ReadonlySet<string> = new Set(['completed', 'skipped'])

/**
 * PRD-319 US-108: Auto moves the setup stage on the server during a reply, so while setup is not finished the
 * workspace is read again, quietly, when a reply ends and when the window regains focus. The setup cards follow it.
 */
export function useSetupRefresh(status: ChatStatus): void {
  const { workspace, quietRefreshWorkspace } = useWorkspace()
  const stage = workspace?.onboarding?.stage
  const settingUp = stage !== undefined && !FINISHED_STAGES.has(stage)
  const readRef = useRef<(() => Promise<void>) | undefined>(undefined)
  readRef.current = settingUp ? quietRefreshWorkspace : undefined

  const replying = status === 'streaming'
  const wasReplying = useRef(replying)
  useEffect(() => {
    if (wasReplying.current && !replying) void readRef.current?.()
    wasReplying.current = replying
  }, [replying])

  const focusReading = useRef(false)
  useEffect(() => {
    // Coming back to the window again and again sends one request at a time.
    const onFocus = async () => {
      if (focusReading.current) return
      focusReading.current = true
      try {
        await readRef.current?.()
      } finally {
        focusReading.current = false
      }
    }
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [])
}
