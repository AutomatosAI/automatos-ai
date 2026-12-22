'use client'

/**
 * PRD-287 §4.4 — what the popup and the several-at-once form show: the list, a model's details,
 * or the key form for a closed provider, each inside the same surface so the person never leaves.
 */
import { ModelDetails } from './model-details'
import { ModelList } from './model-list'
import type { PickMode } from './pick-mode'
import { PopupKeyForm } from './popup-key-form'
import type { KeyPermission } from './use-key-permission'
import type { ModelBrowser } from './use-model-browser'

export interface ModelBrowserViewProps {
  browser: ModelBrowser
  mode: PickMode
  permission: KeyPermission
  /** Whether a key is typed in "Add a key" and not saved, for a card that can close over it. */
  onKeyTyped?: (holds: boolean) => void
}

export function ModelBrowserView({ browser, mode, permission, onKeyTyped }: ModelBrowserViewProps) {
  const { view } = browser
  if (view.kind === 'details') return <ModelDetails model={view.model} mode={mode} permission={permission} onBack={browser.showList} />
  if (view.kind === 'key' && permission === 'yes') {
    return <PopupKeyForm group={view.group} onSaved={browser.keySaved} onCancel={browser.showList} onTyped={onKeyTyped} />
  }
  return <ModelList browser={browser} mode={mode} permission={permission} />
}
