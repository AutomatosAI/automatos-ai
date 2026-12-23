'use client'

/**
 * PRD-301 §4.7 — how each look is stored.
 * - A person's own (PUT /api/themes/studio-look/mine): only what differs from the workspace look, so everything
 *   they leave alone follows the workspace.
 * - The workspace's (PUT /api/themes/studio-look/workspace, `workspace:manage` on the server): the full look and
 *   its locks. Plain *Studio* is stored as no look, so the workspace paints nothing (§1).
 */
import { useMemo } from 'react'

import { useSaveMyStudioLook, useSaveWorkspaceStudioLook } from '@/hooks/use-studio-look'
import { myLookBody, workspaceLookBody } from '@/lib/studio-look/draft'
import type { LookEditorWrite } from './look-editor-frame'

export function useMyLookWrite(): LookEditorWrite {
  const { save, errors } = useSaveMyStudioLook()
  return useMemo<LookEditorWrite>(() => ({
    save: (draft, state, base) => save(myLookBody(draft, base, state)),
    errors,
  }), [save, errors])
}

export function useWorkspaceLookWrite(): LookEditorWrite {
  const { save, errors } = useSaveWorkspaceStudioLook()
  return useMemo<LookEditorWrite>(() => ({
    save: (draft, state) => save(workspaceLookBody(draft, state.presets)),
    errors,
  }), [save, errors])
}
