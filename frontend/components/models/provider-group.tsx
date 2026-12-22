'use client'

/**
 * PRD-287 §4.4 — one provider's models. A callable provider is drawn open with who pays; a provider
 * with no working key is drawn closed, saying so in words and with a lock; opened, it says why, what a
 * key would add, and offers one. The header toggles the group, and its state is announced (`aria-expanded`).
 */
import { useId } from 'react'
import { ChevronDown, ChevronRight, Lock } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { ClosedGroupInfo } from './closed-group'
import type { ModelGroup } from './group-models'
import { NO_WORKING_KEY, groupModelCount, notLoadedYet, whoPaysLabel } from './model-copy'
import { ModelRow } from './model-row'
import type { CatalogModel } from './model-types'
import type { PickMode } from './pick-mode'
import type { KeyPermission } from './use-key-permission'

export interface ProviderGroupProps {
  group: ModelGroup
  open: boolean
  onToggle: (group: ModelGroup) => void
  permission: KeyPermission
  onAddKey: (group: ModelGroup) => void
  mode: PickMode
  onDetails: (model: CatalogModel) => void
  /** Loads the next page, while the server has more. */
  onLoadMore: (() => void) | null
}

function GroupState({ group }: { group: ModelGroup }) {
  if (!group.callable) {
    return (
      <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
        <Lock className="h-3 w-3" aria-hidden="true" />
        {NO_WORKING_KEY}
      </span>
    )
  }
  const pays = whoPaysLabel(group.info?.who_pays)
  return pays ? <span className="text-xs text-muted-foreground">{pays}</span> : null
}

export function ProviderGroupSection({ group, open, onToggle, permission, onAddKey, mode, onDetails, onLoadMore }: ProviderGroupProps) {
  const ids = useId()
  const Chevron = open ? ChevronDown : ChevronRight
  return (
    <section
      aria-labelledby={`${ids}-heading`}
      className="space-y-2"
      data-testid="model-group"
      data-provider={group.provider}
      data-callable={group.callable ? 'true' : 'false'}
    >
      <h3 id={`${ids}-heading`} className="text-sm font-semibold">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={`${ids}-body`}
          onClick={() => onToggle(group)}
          className="flex w-full items-center gap-2 rounded-xl px-1 py-1 text-left transition-colors hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Chevron className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
          <span>{group.label}</span>
          <span className="text-xs font-normal text-muted-foreground">{groupModelCount(group.count)}</span>
          <span className="ml-auto font-normal"><GroupState group={group} /></span>
        </button>
      </h3>
      <div id={`${ids}-body`} className="space-y-2">
        {open && !group.callable && group.info && (
          <ClosedGroupInfo group={group} permission={permission} onAddKey={onAddKey} mode={mode} />
        )}
        {open && group.models.length > 0 && (
          <ul className="space-y-2">
            {group.models.map((model) => (
              <ModelRow key={model.id} model={model} mode={mode} permission={permission} onDetails={onDetails} />
            ))}
          </ul>
        )}
        {open && group.callable && group.unloaded > 0 && onLoadMore && (
          <Button type="button" variant="ghost" size="sm" className="rounded-full text-xs" onClick={onLoadMore} data-testid="group-load-more">
            {notLoadedYet(group.unloaded, group.label)}
          </Button>
        )}
      </div>
    </section>
  )
}
