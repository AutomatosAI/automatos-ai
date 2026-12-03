'use client'

/**
 * PRD-287 §4.5 item 5 — the list while the limit is on: each model's name, the provider that serves it
 * and who pays, with Remove for an owner or admin, and "Add models". Who pays is the provider's, from the
 * Models tab's own catalogue read (its providers block): the limit's read names no payer.
 */
import { NO_WORKING_KEY, whoPaysLabel } from '@/components/models/model-copy'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import { Button } from '@/components/ui/button'
import { LIST_EMPTY, LIST_TITLE, REMOVE, removeFromList } from './limit-copy'
import { LimitAddDialog } from './limit-add-dialog'
import type { ListedModel } from './limit-types'

export interface LimitListProps {
  models: readonly ListedModel[]
  /** The catalogue's providers block; null while it loads or under the install lock. */
  groups: readonly ProviderGroupInfo[] | null
  canChange: boolean
  busy: boolean
  onRemove: (model: ListedModel) => void
  onAdded: () => void
}

/** Who pays a call to the provider, in R5's words; "No working key" when it cannot be called now. */
export function providerPays(groups: readonly ProviderGroupInfo[] | null, provider: string): string | null {
  const group = groups?.find((candidate) => candidate.provider === provider)
  if (!group) return null
  return group.callable ? whoPaysLabel(group.who_pays) : NO_WORKING_KEY
}

function ListedRow({ model, pays, canChange, busy, onRemove }: { model: ListedModel; pays: string | null; canChange: boolean; busy: boolean; onRemove: (model: ListedModel) => void }) {
  return (
    <li className="flex items-center gap-3 rounded-2xl border border-border/30 bg-secondary/20 p-3" data-testid="limit-model" data-model={model.model_id}>
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-medium">{model.display_name}</p>
        <p className="text-xs text-muted-foreground">{[model.provider_label, pays].filter(Boolean).join(' · ')}</p>
      </div>
      {canChange && (
        <Button type="button" variant="ghost" size="sm" className="rounded-full text-xs" disabled={busy}
          onClick={() => onRemove(model)} aria-label={removeFromList(model.display_name, model.provider_label)}>
          {REMOVE}
        </Button>
      )}
    </li>
  )
}

export function LimitList({ models, groups, canChange, busy, onRemove, onAdded }: LimitListProps) {
  return (
    <div className="space-y-2" data-testid="limit-list">
      <p className="text-sm font-medium">{LIST_TITLE} <span className="text-xs font-normal text-muted-foreground">({models.length})</span></p>
      {models.length === 0 ? (
        <p className="text-sm text-warning" data-testid="limit-list-empty">{LIST_EMPTY}</p>
      ) : (
        <ul className="space-y-2">
          {models.map((model) => (
            <ListedRow key={`${model.provider}:${model.model_id}`} model={model} pays={providerPays(groups, model.provider)}
              canChange={canChange} busy={busy} onRemove={onRemove} />
          ))}
        </ul>
      )}
      {canChange && <LimitAddDialog listed={models} onAdded={onAdded} />}
    </div>
  )
}
