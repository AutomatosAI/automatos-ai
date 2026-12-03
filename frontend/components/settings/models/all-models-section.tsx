'use client'

/**
 * PRD-287 §4.5, section 6 — "All models": the model popup's list and details (`components/models`), drawn
 * in the page for reading and searching. Nothing is chosen here (`READ_ONLY`); a closed provider still
 * offers an owner or admin **Add a key**. A link that names a model (`?model=`) opens its details.
 */
import { useEffect, useRef } from 'react'

import { ModelBrowserView } from '@/components/models/model-browser'
import { READ_ONLY } from '@/components/models/pick-mode'
import { useKeyPermission } from '@/components/models/use-key-permission'
import { useModelBrowser } from '@/components/models/use-model-browser'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ALL_MODELS_DESCRIPTION, ALL_MODELS_TITLE, LINKED_MODEL_MISSING } from './models-copy'
import { useLinkedModel } from './use-linked-model'

export interface AllModelsSectionProps {
  /** The `model` parameter of the address, or null. */
  linkedModel: string | null
}

export function AllModelsSection({ linkedModel }: AllModelsSectionProps) {
  const browser = useModelBrowser('list', true)
  const permission = useKeyPermission()
  const linked = useLinkedModel(linkedModel)
  const sectionRef = useRef<HTMLDivElement>(null)
  const opened = useRef<string | null>(null)
  const { showDetails } = browser
  const found = linked.status === 'found' ? linked.model : null

  useEffect(() => {
    if (!found || !linkedModel || opened.current === linkedModel) return
    opened.current = linkedModel
    showDetails(found)
    sectionRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  }, [found, linkedModel, showDetails])

  return (
    <div ref={sectionRef}>
      <Card className="glass-card border-border/40" data-testid="all-models">
        <CardHeader className="pb-3">
          <CardTitle className="text-base">{ALL_MODELS_TITLE}</CardTitle>
          <CardDescription className="text-xs">{ALL_MODELS_DESCRIPTION}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 pt-0">
          {linked.status === 'missing' && (
            <p role="status" className="text-sm text-warning" data-testid="linked-model-missing">{LINKED_MODEL_MISSING}</p>
          )}
          <ModelBrowserView browser={browser} mode={READ_ONLY} permission={permission} />
        </CardContent>
      </Card>
    </div>
  )
}
