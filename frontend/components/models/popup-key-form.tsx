'use client'

/**
 * PRD-287 §4.4 — "Add a key", inside the popup, for the closed provider it was pressed on. It is
 * Settings' own key form (`ApiKeyForm`), given the provider. After a save that works the popup
 * goes back to the list with that provider's group open, and the person carries on choosing.
 */
import { ApiKeyForm } from '@/components/settings/api-key-form'
import type { ModelGroup } from './group-models'
import { addKeyFor } from './model-copy'

export interface PopupKeyFormProps {
  group: ModelGroup
  onSaved: (provider: string) => void
  onCancel: () => void
  onTyped?: (holds: boolean) => void
}

export function PopupKeyForm({ group, onSaved, onCancel, onTyped }: PopupKeyFormProps) {
  return (
    <div data-testid="popup-key-form">
      <ApiKeyForm
        fixedProvider={group.provider}
        header={<h3 className="text-base font-semibold">{addKeyFor(group.label)}</h3>}
        onSaved={() => onSaved(group.provider)}
        onCancel={onCancel}
        onTyped={onTyped}
      />
    </div>
  )
}
