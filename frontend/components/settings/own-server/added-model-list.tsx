'use client'

/**
 * PRD-285 §5.4: the models already added from your own server, each with edit and remove.
 * They are the workspace's installed models served by `own_server`, the rows an agent can pick.
 */
import { Edit, Loader2, Trash2 } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { CatalogModel } from '@/components/models/model-types'
import { readsLabel } from './server-model-list'

interface AddedModelListProps {
  models: CatalogModel[]
  isLoading: boolean
  /** The row being removed, so only its button spins. */
  removingId: number | null
  onEdit: (model: CatalogModel) => void
  onRemove: (model: CatalogModel) => void
}

export function AddedModelList({ models, isLoading, removingId, onEdit, onRemove }: AddedModelListProps) {
  if (isLoading) {
    return (
      <div className="flex items-center py-4 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 mr-2 animate-spin" />
        Loading added models...
      </div>
    )
  }
  if (models.length === 0) {
    return <p className="text-sm text-muted-foreground">No models added yet.</p>
  }

  return (
    <div className="space-y-2" data-testid="added-models">
      {models.map((model) => (
        <div
          key={model.id}
          className="flex items-center justify-between rounded-md border border-border/30 px-3 py-2"
        >
          <div className="min-w-0 space-y-1">
            <p className="truncate text-sm font-medium font-mono">{model.model_id}</p>
            <p className="text-xs text-muted-foreground">{readsLabel(model.context_window)}</p>
            <div className="flex flex-wrap gap-1">
              {model.supports_functions && (
                <Badge variant="outline" className="text-xs">Can use tools</Badge>
              )}
              {model.supports_vision && (
                <Badge variant="outline" className="text-xs">Can read images</Badge>
              )}
              {model.supports_reasoning && (
                <Badge variant="outline" className="text-xs">Thinks before it answers</Badge>
              )}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="sm"
              className="h-7 w-7 p-0"
              onClick={() => onEdit(model)}
              title={`Edit ${model.model_id}`} aria-label={`Edit ${model.model_id}`}
            >
              <Edit className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 w-7 p-0 text-destructive hover:text-destructive"
              disabled={removingId === model.id}
              onClick={() => onRemove(model)}
              title={`Remove ${model.model_id}`}
            >
              {removingId === model.id ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Trash2 className="h-3.5 w-3.5" />
              )}
            </Button>
          </div>
        </div>
      ))}
    </div>
  )
}
