/**
 * PRD-287 §4.5 "Links" — a link to Settings → Models: `/settings/models`, or
 * `/settings/models?model=<key>` when it names a model (PRD-293 §4.3: one address per section,
 * built by `settingsSectionHref`). Old Marketplace LLM links (`/marketplace?tab=llms&item=<key>`)
 * are sent here, `item` carried as `model` (D4, app/marketplace/page.tsx). The key is carried as
 * the link gave it.
 */
import { settingsSectionHref } from './sections'

export const MODELS_MODEL_PARAM = 'model'

/** `/settings/models`. */
export const SETTINGS_MODELS_PATH = settingsSectionHref('models')

/** `/settings/models?model=<key>`, the key encoded. */
export function settingsModelPath(model: string): string {
  return settingsSectionHref('models', { params: { [MODELS_MODEL_PARAM]: model } })
}

/** PRD-315 1.5: the Default model card, an anchor on the page. The other lines that name Auto's model link to it. */
export const MODELS_DEFAULT_ANCHOR = 'model-default'

/** PRD-287 §4.5 item 5: the limit's section on Models, an anchor on the page. */
export const MODELS_LIMIT_ANCHOR = 'model-limit'

/** `/settings/models#model-limit`: where the popup's footer sends an owner or admin. */
export const SETTINGS_MODELS_LIMIT_PATH = settingsSectionHref('models', { hash: MODELS_LIMIT_ANCHOR })

/**
 * PRD-287 §4.7: a provider's block on Models (section 4), an anchor on the page, so a row of "Agents
 * that cannot run" whose key is missing or refused links to the block where the key is added or replaced.
 */
export function providerBlockAnchor(provider: string): string {
  return `model-provider-${provider}`
}

/** `/settings/models#model-provider-<provider>`: the provider's block, where its key is added or replaced. */
export function settingsProviderBlockPath(provider: string): string {
  return settingsSectionHref('models', { hash: providerBlockAnchor(provider) })
}
