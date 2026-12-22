'use client'

/**
 * PRD-301 §4.8 (US-304) — a change of the person's saved looks, stored at once: PUT /api/themes/studio-look/mine
 * with the new list and the person's fields as the server last answered them, never the unsaved draft's. A
 * refusal rejects with the server's sentence, for the dialog or the row to show.
 */
import { useCallback } from 'react'

import { useSaveMyStudioLook } from '@/hooks/use-studio-look'
import type { SavedStudioLook } from '@/lib/studio-look/contract'
import { useLookEditor } from './look-editor'

export type SaveSavedLooks = (saved: readonly SavedStudioLook[]) => Promise<void>

export function useSaveSavedLooks(): SaveSavedLooks {
  const { save } = useSaveMyStudioLook()
  const { fields } = useLookEditor().state.mine
  return useCallback((saved) => save({ fields, saved }), [save, fields])
}
