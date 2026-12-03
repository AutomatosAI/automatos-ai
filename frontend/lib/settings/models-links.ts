/**
 * PRD-287 §4.5 "Links" — a link to Settings → Models: `/settings?tab=models`, or
 * `/settings?tab=models&model=<key>` when it names a model. Old Marketplace LLM links
 * (`/marketplace?tab=llms&item=<key>`) are sent here, `item` carried as `model` (D4,
 * app/marketplace/page.tsx). The key is carried as the link gave it.
 */

export const SETTINGS_PATH = '/settings'
export const SETTINGS_TAB_PARAM = 'tab'
export const MODELS_TAB_VALUE = 'models'
export const MODELS_MODEL_PARAM = 'model'

/** `/settings?tab=models`. */
export const SETTINGS_MODELS_PATH = `${SETTINGS_PATH}?${new URLSearchParams({ [SETTINGS_TAB_PARAM]: MODELS_TAB_VALUE })}`

/** `/settings?tab=models&model=<key>`, the key encoded. */
export function settingsModelPath(model: string): string {
  const query = new URLSearchParams({ [SETTINGS_TAB_PARAM]: MODELS_TAB_VALUE, [MODELS_MODEL_PARAM]: model })
  return `${SETTINGS_PATH}?${query}`
}

/** PRD-287 §4.5 item 5: the limit's section on the Models tab, an anchor on the page. */
export const MODELS_LIMIT_ANCHOR = 'model-limit'

/** `/settings?tab=models#model-limit`: where the popup's footer sends an owner or admin. */
export const SETTINGS_MODELS_LIMIT_PATH = `${SETTINGS_MODELS_PATH}#${MODELS_LIMIT_ANCHOR}`

/**
 * PRD-287 §4.7: a provider's block on the Models tab (section 4), an anchor on the page, so a row of "Agents
 * that cannot run" whose key is missing or refused links to the block where the key is added or replaced.
 */
export function providerBlockAnchor(provider: string): string {
  return `model-provider-${provider}`
}
