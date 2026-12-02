/**
 * PRD-287 §4.4 — the popup's models, grouped by the provider that serves them.
 *
 * The groups follow the server's providers block (`provider_groups`): callable providers first,
 * then the ones with no working key, which are drawn closed with what a key would add. Under the
 * install lock there is no block, so the groups come from the models themselves and none is closed.
 * Within a group the provider's suggested model comes first, then the server's order.
 */
import type { CatalogModel, ProviderGroupInfo } from './model-types'

export interface ModelGroup {
  provider: string
  label: string
  callable: boolean
  /** The server's providers block entry; null under the install lock. */
  info: ProviderGroupInfo | null
  models: readonly CatalogModel[]
}

function suggestedFirst(models: readonly CatalogModel[]): CatalogModel[] {
  return [...models.filter((model) => model.is_suggested), ...models.filter((model) => !model.is_suggested)]
}

function byProvider(models: readonly CatalogModel[]): Map<string, CatalogModel[]> {
  return models.reduce((groups, model) => {
    const key = model.serving_provider
    return new Map(groups).set(key, [...(groups.get(key) ?? []), model])
  }, new Map<string, CatalogModel[]>())
}

/** Groups drawn from the models alone (the install lock, or a provider the block does not name). */
function groupsOfModels(entries: ReadonlyArray<[string, CatalogModel[]]>): ModelGroup[] {
  const groups = entries.map(([provider, models]) => ({
    provider,
    label: models[0]?.serving_provider_label ?? provider,
    callable: models.some((model) => model.callable),
    info: null,
    models: suggestedFirst(models),
  }))
  return [...groups.filter((group) => group.callable), ...groups.filter((group) => !group.callable)]
}

/**
 * The groups to draw. `narrowed` (a search or a filter is set): only providers with a model on
 * the page, since the block's counts are not narrowed; otherwise every provider with a model.
 */
export function groupModels(
  models: readonly CatalogModel[],
  blocks: readonly ProviderGroupInfo[] | null,
  narrowed: boolean,
): ModelGroup[] {
  const found = byProvider(models)
  if (!blocks) return groupsOfModels([...found.entries()])
  const named = new Set(blocks.map((block) => block.provider))
  const fromBlocks = blocks
    .map((info) => ({
      provider: info.provider, label: info.label, callable: info.callable, info,
      models: suggestedFirst(found.get(info.provider) ?? []),
    }))
    .filter((group) => group.models.length > 0 || (!narrowed && group.info.model_count > 0))
  const unnamed = groupsOfModels([...found.entries()].filter(([provider]) => !named.has(provider)))
  return [...fromBlocks.filter((group) => group.callable), ...unnamed, ...fromBlocks.filter((group) => !group.callable)]
}
