'use client'

/**
 * PRD-287 §4.4 (US-303) — the model of an install default (the default for Auto, and the model
 * for system calls) on System Settings > System & Embeddings: the closed field, in place of the
 * provider dropdown and the box an id was typed into, so only a model the catalogue lists can be
 * saved. A pick writes the card's `model` and `provider` rows together. The embeddings card keeps
 * its own controls.
 */
import { Label } from '@/components/ui/label'
import { ModelField } from '@/components/models/model-field'
import type { ModelPurpose } from '@/components/models/model-types'

export const TIER_MODEL_LABEL = 'Model'

/** The rows the field stands in for. */
export const TIER_MODEL_KEYS: ReadonlySet<string> = new Set(['provider', 'model'])

/** The cards that choose a chat model, and what for: Auto's seat, or the install's system calls. */
const TIER_MODEL_PURPOSES: Readonly<Record<string, ModelPurpose>> = {
  orchestrator_llm: 'auto',
  system_llm: 'list',
}

/** The purpose the card's model is chosen for; null for a card with no chat model (embeddings). */
export function tierModelPurpose(category: string): ModelPurpose | null {
  return TIER_MODEL_PURPOSES[category] ?? null
}

interface TierModelFieldProps {
  purpose: ModelPurpose
  model: string
  provider: string
  /** The pick: the card's `model` and `provider` rows. */
  onPick: (model: string, provider: string) => void
}

export function TierModelField({ purpose, model, provider, onPick }: TierModelFieldProps) {
  return (
    <div className="space-y-2" data-testid="tier-model">
      <Label>{TIER_MODEL_LABEL}</Label>
      <ModelField label={TIER_MODEL_LABEL} purpose={purpose} value={{ model_id: model, provider }} onChange={onPick} />
    </div>
  )
}
