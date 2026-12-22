'use client'

/**
 * PRD-301 §4.3, §4.7 (US-301 to US-304) — Settings → Workspace look (Workspace): the look every member starts
 * from, and which of Colours, Fonts and Shape they may change (the locks). Density and motion here are the
 * workspace's default; each member may still change their own (D8).
 *
 * Owners and admins change it (PUT /api/themes/studio-look/workspace, `workspace:manage` on the server). Editors
 * and viewers read it: every value as words, no preset to pick, no lock to move, no reset and no Save bar (D29).
 * Saving plain *Studio* stores no look, so the workspace paints nothing (§1).
 */
import { useMemo } from 'react'

import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { useSaveWorkspaceStudioLook } from '@/hooks/use-studio-look'
import { workspaceLookBody } from '@/lib/studio-look/draft'
import { LookEditorFrame } from './look-editor-frame'
import type { LookEditorWrite } from './look-editor-frame'

export function WorkspaceLookSection({ readOnly }: SectionBodyProps) {
  const { save, errors } = useSaveWorkspaceStudioLook()
  const write = useMemo<LookEditorWrite>(() => ({
    save: (draft, state) => save(workspaceLookBody(draft, state.presets)),
    errors,
  }), [save, errors])
  return <LookEditorFrame layer="workspace" readOnly={readOnly} write={write} />
}
