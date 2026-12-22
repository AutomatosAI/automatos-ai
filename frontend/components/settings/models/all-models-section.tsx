'use client'

/**
 * PRD-287 §4.5, section 6 — "All models": the model popup's list and details (`components/models`), drawn
 * in the page for reading and searching. Nothing is chosen here (`READ_ONLY`); a closed provider still
 * offers an owner or admin **Add a key**.
 *
 * The card opens and closes (PRD-315 1.3). The list is read the first time it is opened, and kept from then on, so
 * a search or a model's details are still there when it is opened again. A link that names a model (`?model=`)
 * opens the card on that model's details, once.
 */
import { useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'

import { ModelBrowserView } from '@/components/models/model-browser'
import { READ_ONLY } from '@/components/models/pick-mode'
import { useKeyPermission } from '@/components/models/use-key-permission'
import { useModelBrowser } from '@/components/models/use-model-browser'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { ALL_MODELS_DESCRIPTION, ALL_MODELS_TITLE, LINKED_MODEL_MISSING } from './models-copy'
import { useLinkedModel } from './use-linked-model'

export interface AllModelsSectionProps {
  /** The `model` parameter of the address, or null. */
  linkedModel: string | null
  /** The closed card's line: how many models from how many providers. */
  summary: string | undefined
  opening: CardOpening
}

interface ModelsToReadProps {
  linkedModel: string | null
  open: boolean
  section: RefObject<HTMLDivElement>
  onKeyTyped: (holds: boolean) => void
}

function ModelsToRead({ linkedModel, open, section, onKeyTyped }: ModelsToReadProps) {
  const browser = useModelBrowser('list', true)
  const permission = useKeyPermission()
  const linked = useLinkedModel(linkedModel)
  const shown = useRef<string | null>(null)
  const { showDetails } = browser
  const found = linked.status === 'found' ? linked.model : null

  useEffect(() => {
    if (!open || !found || !linkedModel || shown.current === linkedModel) return
    shown.current = linkedModel
    showDetails(found)
    section.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  }, [open, found, linkedModel, showDetails, section])

  return (
    <div className="space-y-3 py-3">
      {linked.status === 'missing' && (
        <p role="status" className="text-sm text-warning" data-testid="linked-model-missing">{LINKED_MODEL_MISSING}</p>
      )}
      <ModelBrowserView browser={browser} mode={READ_ONLY} permission={permission} onKeyTyped={onKeyTyped} />
    </div>
  )
}

/** Opens the card for each new model a link names; closing it afterwards is the person's. */
function useOpensForLinkedModel(linkedModel: string | null, onOpenChange: (open: boolean) => void): void {
  const asked = useRef<string | null>(null)
  useEffect(() => {
    if (!linkedModel || asked.current === linkedModel) return
    asked.current = linkedModel
    onOpenChange(true)
  }, [linkedModel, onOpenChange])
}

export function AllModelsSection({ linkedModel, summary, opening }: AllModelsSectionProps) {
  const sectionRef = useRef<HTMLDivElement>(null)
  const [opened, setOpened] = useState(opening.open)
  const [keyTyped, setKeyTyped] = useState(false)
  if (opening.open && !opened) setOpened(true)
  useOpensForLinkedModel(linkedModel, opening.onOpenChange)
  return (
    <div ref={sectionRef}>
      <SettingsCard title={ALL_MODELS_TITLE} description={ALL_MODELS_DESCRIPTION} summary={summary} unsaved={keyTyped} testId="all-models" {...opening}>
        {opened && <ModelsToRead linkedModel={linkedModel} open={opening.open} section={sectionRef} onKeyTyped={setKeyTyped} />}
      </SettingsCard>
    </div>
  )
}
