/**
 * PRD-287 §4.5 item 5 — what the several-at-once form offers when it adds to a list.
 *
 * - The models already on the list are left out (`hide`), so the form lists only what can be added.
 * - A reason that bars choosing a model for an agent need not bar ticking it here (`tickableReason`):
 *   under the owner's limit the catalogue marks every model off the list `outside_limit`, and adding
 *   it to the list is exactly how such a model comes in. Any other reason still bars it.
 *
 * Pure: the groups go in, new groups come out; the catalogue's own rows are never changed.
 */
import type { ModelGroup } from './group-models'
import { isSameRoute } from './model-types'
import type { CatalogModel, ModelRoute } from './model-types'

export interface PickScope {
  /** Routes the form does not offer: those already on the list. */
  hide: readonly ModelRoute[]
  /** A reason code that does not bar ticking a model in this form; null: every reason bars. */
  tickableReason: string | null
}

function offered(model: CatalogModel, hide: readonly ModelRoute[]): boolean {
  return !hide.some((route) => isSameRoute(route, model))
}

/** The model as this form sees it: tickable when the only thing barring it is `reason`. */
export function unbarred(model: CatalogModel, reason: string | null): CatalogModel {
  if (!reason || model.not_choosable_reason?.code !== reason) return model
  return { ...model, choosable: true, not_choosable_reason: null }
}

/** The groups with the hidden routes left out (and counted out) and the tickable reason lifted. */
export function scopedGroups(groups: readonly ModelGroup[], scope: PickScope): ModelGroup[] {
  return groups
    .map((group) => {
      const models = group.models
        .filter((model) => offered(model, scope.hide))
        .map((model) => unbarred(model, scope.tickableReason))
      const hidden = group.models.length - models.length
      return { ...group, models, count: Math.max(0, group.count - hidden) }
    })
    .filter((group) => group.models.length > 0 || group.count > 0)
}
