'use client'

/**
 * PRD-293 US-404 (PRD-287 US-303) — Auto's model, temperature and output limit. The model is the closed model
 * field; while Auto follows the install's default the field says so, and Reset on a chosen model returns Auto to
 * it. The install's model policy, when it locks models, says so above the rows. Every edit waits for Save.
 * Under Auto's model, the model for dashboards (PRD-300, ./dashboards-model-row.tsx).
 */
import { ModelField } from '@/components/models/model-field'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { ModelPolicyNotice } from '@/components/settings/ModelPolicyNotice'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { AutoCard } from './auto-card'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { MODEL_PATH } from './auto-values'
import { NumberControl } from './controls'
import { DashboardsModelRow } from './dashboards-model-row'
import { HELP, tokensLine } from './copy'

const AUTO_MODEL_LABEL = "Auto's model"
const PROVIDER_PATH = 'llm.provider'
const TEMPERATURE_PATH = 'llm.temperature'
const MAX_TOKENS_PATH = 'llm.max_tokens'
const TEMPERATURE_STEP = '0.1'
const DECIMAL = 10

function joined(parts: readonly (string | null)[]): string {
  return parts.filter(Boolean).join(' · ')
}

export function ModelCard({ opening }: { readonly opening: CardOpening }) {
  const form = useAutoForm()
  const policy = useModelPolicy()
  const provider = String(useShown(PROVIDER_PATH) ?? '')
  const modelId = String(useShown(MODEL_PATH) ?? '')
  const temperature = useShown(TEMPERATURE_PATH)
  const maxTokens = useShown(MAX_TOKENS_PATH)
  const picked = MODEL_PATH in form.edits || PROVIDER_PATH in form.edits
  const follows = Boolean(form.read.llm?.follows_install_default) && !picked
  const model = joined([provider || null, modelId || null])
  const tokens = typeof maxTokens === 'number' ? tokensLine(maxTokens) : null
  const summary = joined([model || null, temperature === undefined ? null : `Temperature ${temperature}`, tokens])
  return (
    <AutoCard id="model" opening={opening} summary={summary}>
      <ModelPolicyNotice locked={policy.locked} policy={policy} />
      <AutoRow
        path={MODEL_PATH} help={HELP.model} value={model || null}
        control={() => (
          <ModelField label={AUTO_MODEL_LABEL} purpose="auto" value={{ model_id: modelId, provider }}
            onChange={(pickedId, servedBy) => form.pickModel(servedBy, pickedId)} followsInstallDefault={follows} />
        )}
      />
      <DashboardsModelRow />
      <AutoRow
        path={TEMPERATURE_PATH} help={HELP.temperature} value={temperature === undefined ? null : String(temperature)}
        control={(ids) => (
          <NumberControl ids={ids} step={TEMPERATURE_STEP} value={temperature === undefined ? '' : Number(temperature)}
            onChange={(text) => form.edit(TEMPERATURE_PATH, parseFloat(text) || 0)} />
        )}
      />
      <AutoRow
        path={MAX_TOKENS_PATH} help={HELP.maxTokens} value={tokens}
        control={(ids) => (
          <NumberControl ids={ids} value={maxTokens === undefined ? '' : Number(maxTokens)}
            onChange={(text) => form.edit(MAX_TOKENS_PATH, parseInt(text, DECIMAL) || 0)} />
        )}
      />
    </AutoCard>
  )
}
