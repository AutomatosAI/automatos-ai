'use client'

/**
 * PRD-287 §4.4 — the popup's footer: "Show models without tool calling" for Auto and an agent (D6:
 * such models are left out unless asked, and shown they stay choosable with a note), and a line
 * when the install is locked to the models its operator chose.
 */
import { useId } from 'react'
import { Lock } from 'lucide-react'

import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { INSTALL_LOCKED, SHOW_NO_TOOLS } from './model-copy'
import type { ModelPurpose } from './model-types'

/** The purposes a model is chosen to use tools for (the server's `TOOL_PURPOSES`). */
const TOOL_PURPOSES: ReadonlySet<ModelPurpose> = new Set<ModelPurpose>(['auto', 'agent'])

export interface BrowserFooterProps {
  purpose: ModelPurpose
  includeNoTools: boolean
  onIncludeNoTools: (value: boolean) => void
  locked: boolean
}

export function BrowserFooter({ purpose, includeNoTools, onIncludeNoTools, locked }: BrowserFooterProps) {
  const switchId = useId()
  const offersNoTools = TOOL_PURPOSES.has(purpose)
  if (!offersNoTools && !locked) return null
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
    </div>
  )
}
