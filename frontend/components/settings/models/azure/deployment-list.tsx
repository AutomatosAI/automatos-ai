'use client'

/**
 * PRD-287 US-204 and US-307 — the named deployments: each one's shown name, its name on Azure and the
 * model it runs, with Change and Remove where the list may be changed.
 */
import { Loader2, Pencil, Trash2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { NO_DEPLOYMENTS, runsModel } from './deployment-copy'
import type { AzureDeployment } from './deployment-types'

export interface DeploymentListProps {
  deployments: readonly AzureDeployment[]
  /** Change and Remove are offered. */
  writable: boolean
  /** The row being removed, so only its button spins. */
  removingId: number | null
  onChange: (deployment: AzureDeployment) => void
  onRemove: (deployment: AzureDeployment) => void
}

function DeploymentRow({ deployment, writable, removing, onChange, onRemove }: Omit<DeploymentListProps, 'deployments' | 'removingId'> & {
  deployment: AzureDeployment
  removing: boolean
}) {
  const shown = deployment.display_name || deployment.model_id
  return (
    <li className="flex items-center justify-between gap-3 rounded-2xl border border-border/30 bg-secondary/20 px-3 py-2" data-testid="deployment-row" data-deployment={deployment.model_id}>
      <div className="min-w-0 space-y-0.5">
        <p className="truncate text-sm font-medium">{shown}</p>
        <p className="truncate text-xs text-muted-foreground">
          <span className="font-mono">{deployment.model_id}</span>
          {deployment.model_family && ` · ${runsModel(deployment.model_family)}`}
        </p>
      </div>
      {writable && (
        <div className="flex shrink-0 items-center gap-1">
          <Button type="button" variant="ghost" size="sm" className="h-7 w-7 p-0" onClick={() => onChange(deployment)} aria-label={`Change ${shown}`}>
            <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 w-7 p-0 text-destructive hover:text-destructive"
            disabled={removing}
            onClick={() => onRemove(deployment)}
            aria-label={`Remove ${shown}`}
          >
            {removing ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
          </Button>
        </div>
      )}
    </li>
  )
}

export function DeploymentList({ deployments, writable, removingId, onChange, onRemove }: DeploymentListProps) {
  if (deployments.length === 0) return <p className="text-sm text-muted-foreground">{NO_DEPLOYMENTS}</p>
  return (
    <ul className="space-y-2">
      {deployments.map((deployment) => (
        <DeploymentRow
          key={deployment.id}
          deployment={deployment}
          writable={writable}
          removing={removingId === deployment.id}
          onChange={onChange}
          onRemove={onRemove}
        />
      ))}
    </ul>
  )
}
