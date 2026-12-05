'use client'

/**
 * PRD-287 §4.4 — the popup's footer: "Show models without tool calling" for Auto and an agent (D6:
 * such models are left out unless asked, and shown they stay choosable with a note), a line when
 * the install is locked to the models its operator chose, and a line when the workspace is limited
 * to its chosen models (US-401), with a link to that list for an owner or admin. The server already
 * lists only the list under the limit; nothing is filtered here.
 */
import { useId } from 'react'
import { ListChecks, Lock } from 'lucide-react'

import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { useWorkspace } from '@/components/workspace-provider'
import { SETTINGS_MODELS_LIMIT_PATH } from '@/lib/settings/models-links'
import { CHANGE_THE_LIST, INSTALL_LOCKED, SHOW_NO_TOOLS, WORKSPACE_LIMITED } from './model-copy'
import type { ModelPurpose } from './model-types'

/** The purposes a model is chosen to use tools for (the server's `TOOL_PURPOSES`). */
const TOOL_PURPOSES: ReadonlySet<ModelPurpose> = new Set<ModelPurpose>(['auto', 'agent'])

export interface BrowserFooterProps {
  purpose: ModelPurpose
  includeNoTools: boolean
  onIncludeNoTools: (value: boolean) => void
  locked: boolean
  /** The workspace is limited to its chosen models. */
  limited: boolean
}

/** "This workspace is limited to chosen models.", and for an owner or admin, a link to the list. */
function LimitedLine() {
  const { workspace } = useWorkspace()
  return (
    <p className="flex flex-wrap items-center gap-1 text-xs text-muted-foreground" data-testid="workspace-limited">
      <ListChecks className="h-3 w-3" aria-hidden="true" />
      {WORKSPACE_LIMITED}
      {isWorkspaceManager(workspace?.role) && (
        <a href={SETTINGS_MODELS_LIMIT_PATH} className="text-primary underline-offset-4 hover:underline" data-testid="limit-link">
          {CHANGE_THE_LIST}
        </a>
      )}
    </p>
  )
}

export function BrowserFooter({ purpose, includeNoTools, onIncludeNoTools, locked, limited }: BrowserFooterProps) {
  const switchId = useId()
  const offersNoTools = TOOL_PURPOSES.has(purpose)
  if (!offersNoTools && !locked && !limited) return null
  return (
    <div className="flex flex-col gap-2 border-t border-border/30 pt-3 sm:flex-row sm:items-center sm:justify-between" data-testid="model-popup-footer">
      {offersNoTools && (
        <div className="flex items-center gap-2">
          <Switch id={switchId} checked={includeNoTools} onCheckedChange={onIncludeNoTools} />
          <Label htmlFor={switchId} className="text-xs font-normal text-muted-foreground">{SHOW_NO_TOOLS}</Label>
        </div>
      )}
      {locked && (
        <p className="flex items-center gap-1 text-xs text-muted-foreground" data-testid="install-locked">
          <Lock className="h-3 w-3" aria-hidden="true" />
          {INSTALL_LOCKED}
        </p>
      )}
      {limited && <LimitedLine />}
    </div>
  )
}
