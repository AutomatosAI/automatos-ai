'use client'

/**
 * PRD-287 §4.5 "Links" — `/settings?tab=models&model=<key>` opens that model's details in "All models".
 * The key is `<serving provider>:<model id>` (the old Marketplace's route key, carried by
 * `lib/settings/models-links.ts`) or a bare model id. A model id can itself hold a colon
 * (`llama3:8b`), so a key read as a route that finds nothing is looked up once more as a bare id.
 * The lookup is the closed field's own (`useCurrentModel`).
 */
import type { CurrentModel } from '@/components/models/use-current-model'
import { useCurrentModel } from '@/components/models/use-current-model'
import type { CatalogModel } from '@/components/models/model-types'
import { parseModelKey } from './models-summary'

export type LinkedModel =
  | { status: 'none' }
  | { status: 'loading' }
  | { status: 'found'; model: CatalogModel }
  | { status: 'missing' }

function fromLookup(lookup: CurrentModel): LinkedModel {
  if (lookup.status === 'found') return { status: 'found', model: lookup.model }
  if (lookup.status === 'missing' || lookup.status === 'failed') return { status: 'missing' }
  return lookup.status === 'none' ? { status: 'none' } : { status: 'loading' }
}

export function useLinkedModel(key: string | null): LinkedModel {
  const route = parseModelKey(key ?? '')
  const first = useCurrentModel(route, 'list')
  const asBareId = Boolean(key && route.provider && first.status === 'missing')
  const second = useCurrentModel({ model_id: asBareId ? key : null, provider: null }, 'list')
  if (!key) return { status: 'none' }
  return asBareId ? fromLookup(second) : fromLookup(first)
}
