'use client'

/**
 * PRD-285 §5.4: what your own model server lists, each model marked added or with "Add".
 *
 * A refusal (no server saved, 409; the server cannot be reached, refuses the key or sends no
 * model list, 502) is shown as the backend sent it.
 */
import { Loader2, Plus } from 'lucide-react'
import type { UseQueryResult } from '@tanstack/react-query'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ApiHttpError } from '@/lib/api-client'
import type { AvailableServerModels, ServerModel } from './own-server-types'

interface ServerModelListProps {
  available: Pick<UseQueryResult<AvailableServerModels, ApiHttpError>, 'data' | 'error' | 'isError' | 'isLoading'>
  onAdd: (model: ServerModel) => void
}

/** "Reads 32,767 tokens", or a plain note when the server did not report a size. */
export function readsLabel(contextWindow: number | null): string {
  return contextWindow ? `Reads ${contextWindow.toLocaleString()} tokens` : 'Size not reported'
}

export function ServerModelList({ available, onAdd }: ServerModelListProps) {
  if (available.isLoading) {
    return (
      <div className="flex items-center py-4 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 mr-2 animate-spin" />
        Asking your server for its models...
      </div>
    )
  }
  if (available.isError) {
    return (
      <p role="alert" className="text-sm text-destructive" data-testid="server-models-error">
        {available.error?.message}
      </p>
    )
  }
  const data = available.data
  if (!data) return null

  return (
    <div className="space-y-2" data-testid="server-models">
      <p className="text-xs text-muted-foreground">
        From <span className="font-mono">{data.host}</span>
      </p>
      {data.models.length === 0 && <p className="text-sm text-muted-foreground">Your server lists no models.</p>}
      {data.models.map((model) => (
        <div
          key={model.model_id}
          className="flex items-center justify-between rounded-md border border-border/30 px-3 py-2"
        >
          <div className="min-w-0">
            <p className="truncate text-sm font-medium font-mono">{model.model_id}</p>
            <p className="text-xs text-muted-foreground">{readsLabel(model.context_window)}</p>
          </div>
          {model.added ? (
            <Badge variant="outline" className="text-xs text-success border-success/30">
              Added
            </Badge>
          ) : (
            <Button variant="outline" size="sm" onClick={() => onAdd(model)} aria-label={`Add ${model.model_id}`}>
              <Plus className="h-3.5 w-3.5 mr-1" />
              Add
            </Button>
          )}
        </div>
      ))}
    </div>
  )
}
