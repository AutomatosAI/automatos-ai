'use client'

/**
 * PRD-287 §4.4 (US-303) — Auto's model in Settings > Orchestrator: the closed field, in place of
 * the provider and model dropdowns (the "Local Model" entry went with them). A pick edits the LLM
 * block the screen saves (`PUT /api/workspaces/current/orchestrator`) as the pair the field hands
 * back. While Auto follows the install's default (the block's `follows_install_default`, the Auto
 * row's own marker) the field says so; "Reset to this install's default" goes back to it.
 */
import { RotateCcw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { Label } from '@/components/ui/label'
import { ModelField } from '@/components/models/model-field'
import type { LLMConfig, LLMPatch } from './orchestrator-settings-config'

export const AUTO_MODEL_LABEL = "Auto's model"
export const RESET_TO_INSTALL_DEFAULT = "Reset to this install's default"

interface AutoModelFieldProps {
  llm: LLMConfig | null | undefined
  onLLMPatch: LLMPatch
  /** Saves the install's default as Auto's model, so Auto follows it again. */
  onReset: () => void
  saving: boolean
}

export function AutoModelField({ llm, onLLMPatch, onReset, saving }: AutoModelFieldProps) {
  // A pick is this workspace's choice until the save answers (the server marks the default's own pair as following it).
  const pick = (modelId: string, servingProvider: string) =>
    onLLMPatch({ provider: servingProvider, model_id: modelId, follows_install_default: false })
  return (
    <div className="space-y-2" data-testid="auto-model">
      <Label className="flex items-center gap-1">{AUTO_MODEL_LABEL} <InlineHelp id="settings.llm.model" size="sm" /></Label>
      <ModelField
        label={AUTO_MODEL_LABEL}
        purpose="auto"
        value={{ model_id: llm?.model_id, provider: llm?.provider }}
        onChange={pick}
        followsInstallDefault={Boolean(llm?.follows_install_default)}
      />
      <Button variant="ghost" size="sm" onClick={onReset} disabled={saving}>
        <RotateCcw className="h-4 w-4 mr-2" />
        {RESET_TO_INSTALL_DEFAULT}
      </Button>
    </div>
  )
}
