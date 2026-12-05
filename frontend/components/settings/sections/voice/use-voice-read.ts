'use client'

/**
 * PRD-293 US-408, US-211 — Settings → Voice's one read, `GET /api/voice/live-status` (`getVoiceSettings`): both
 * switches for everyone who may open the section, the month's minutes, and, for the operator only, the card "For
 * the whole install" (each of the provider's secrets set or not set, when and by whom, never a value).
 *
 * The read is the section's own, under a key of its own: it throws when it fails, so the section shows its failed
 * card with Retry, never a switch drawn from defaults. The workspace's switch saves through
 * `PUT /api/workspaces/current/voice-live` with `{voice_live: {enabled}}`, as it always has; then the section and
 * the workspace are read again, so the Live chip and every theme's voice button follow.
 */
import { useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { liveRefusalSentence } from '@/lib/voice/live/refusal'
import { getVoiceSettings } from '@/lib/voice/live/settings-read'
import type { VoiceSettingsRead } from '@/lib/voice/live/settings-read'
import { FAILED_DETAIL } from './copy'

const VOICE_READ_KEY: readonly string[] = ['settings', 'voice']

/** The live-status reason the plan gives when it has no Auto Live (the first of the mint's gates). */
export const PLAN_REASON = 'voice_live_plan_required'

export interface VoiceRead {
  readonly read: SectionRead
  /** Undefined until the read has answered. */
  readonly data: VoiceSettingsRead | undefined
  /** Reads the section again. */
  readAgain(): Promise<void>
  /** Saves the workspace's switch; rejects, in the person's words, when the server refused it. */
  saveWorkspaceSwitch(next: boolean): Promise<void>
}

/**
 * A refused save in the person's words, its status kept: a coded refusal (the plan's) becomes its sentence, a
 * sentence the server wrote stays as it is.
 */
function refusalInWords(error: unknown): Error {
  const status = (error as { status?: unknown } | null)?.status
  return Object.assign(new Error(liveRefusalSentence(error)), { status })
}

export function useVoiceRead(): VoiceRead {
  const { refreshWorkspace } = useWorkspace()
  const query = useQuery({ queryKey: VOICE_READ_KEY, queryFn: getVoiceSettings, refetchOnWindowFocus: false })
  const { refetch } = query

  const readAgain = useCallback(async () => {
    await refetch()
  }, [refetch])

  const saveWorkspaceSwitch = useCallback(async (next: boolean) => {
    try {
      await apiClient.setWorkspaceVoiceLiveEnabled(next)
    } catch (error) {
      throw refusalInWords(error)
    }
    await Promise.all([refetch(), refreshWorkspace()])
  }, [refetch, refreshWorkspace])

  return { read: sectionReadOf([query], FAILED_DETAIL), data: query.data, readAgain, saveWorkspaceSwitch }
}
