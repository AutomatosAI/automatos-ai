'use client'

/**
 * PRD-287 US-204 and US-307 — one scope's deployments in the Azure OpenAI block: the list, "Name a
 * deployment", Change and Remove, which asks first (PRD-315 8.5). A refusal (a name already named, no own key, an
 * install that cannot call Azure, a removal while agents use it) is shown in the server's own sentence, a removal's in
 * the question. Where the list may not be changed (a workspace not on its own Azure key), it is drawn without actions,
 * with `notice` saying why. In a card that already carries its title, it is given none, so nothing is said twice
 * (PRD-315 1.8).
 */
import { useState } from 'react'
import { toast } from 'sonner'
import { Plus } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { Button } from '@/components/ui/button'
import { RemoveQuestion } from '../../parts/remove-question'
import {
  DEPLOYMENTS_FAILED, LOADING_DEPLOYMENTS, NAME_A_DEPLOYMENT, REMOVE_DEPLOYMENT_LINE, deploymentNamed, deploymentRemoved, deploymentSaved,
  removeDeploymentTitle,
} from './deployment-copy'
import { DeploymentForm } from './deployment-form'
import { DeploymentList } from './deployment-list'
import { EMPTY_DEPLOYMENT, changesBody, createBody, valuesOf } from './deployment-types'
import type { AzureDeployment, DeploymentFormTarget, DeploymentFormValues, DeploymentScope } from './deployment-types'
import { useAzureDeployments } from './use-azure-deployments'

export interface AzureDeploymentsProps {
  scope: DeploymentScope
  /** The list's own heading and line; left out where the card around it carries them. */
  title?: string
  description?: string
  writable: boolean
  /** Why the list cannot be changed here, when it cannot. */
  notice?: string | null
  /** Told whether the form holds something typed and not saved. Pass a stable function. */
  onTyped?: (typed: boolean) => void
}

function useDeploymentActions(scope: DeploymentScope) {
  const api = useAzureDeployments(scope)
  const [target, setTarget] = useState<DeploymentFormTarget | null>(null)
  const [refusal, setRefusal] = useState<string | null>(null)
  const [removing, setRemoving] = useState<AzureDeployment | null>(null)
  const refuse = (error: Error) => setRefusal(error.message)
  const open = (next: DeploymentFormTarget | null) => {
    setRefusal(null)
    setTarget(next)
  }
  const save = (values: DeploymentFormValues) => {
    setRefusal(null)
    const name = values.model_id.trim()
    const done = (message: string) => () => {
      toast.success(message)
      setTarget(null)
    }
    if (target?.mode === 'edit') {
      const changes = changesBody(values, target.values)
      api.change.mutate({ id: target.id, changes }, { onSuccess: done(deploymentSaved(name)), onError: refuse })
      return
    }
    api.add.mutate(createBody(values), { onSuccess: done(deploymentNamed(name)), onError: refuse })
  }
  const askRemove = (deployment: AzureDeployment | null) => {
    setRefusal(null)
    setRemoving(deployment)
  }
  const remove = async (deployment: AzureDeployment) => {
    await api.remove.mutateAsync(deployment.id)
    toast.success(deploymentRemoved(deployment.model_id))
  }
  return { api, target, refusal, removing, open, save, askRemove, remove }
}

export function AzureDeployments({ scope, title, description, writable, notice = null, onTyped }: AzureDeploymentsProps) {
  const { api, target, refusal, removing, open, save, askRemove, remove } = useDeploymentActions(scope)
  const { list } = api
  return (
    <section className="space-y-2" data-testid={`azure-deployments-${scope}`}>
      {title && (
        <div>
          <h4 className="text-sm font-medium">{title}</h4>
          {description && <p className="text-xs text-muted-foreground">{description}</p>}
        </div>
      )}
      {notice && <p className="text-xs text-muted-foreground" data-testid="deployments-notice">{notice}</p>}
      {refusal && <p role="alert" className="text-sm text-destructive" data-testid="deployments-refusal">{refusal}</p>}
      {list.isLoading && <p className="text-sm text-muted-foreground">{LOADING_DEPLOYMENTS}</p>}
      {list.isError && <ErrorState description={list.error?.message || DEPLOYMENTS_FAILED} onRetry={() => void list.refetch()} className="py-3" />}
      {list.data && (
        <DeploymentList
          deployments={list.data}
          writable={writable && target === null}
          removingId={api.remove.isLoading ? api.remove.variables ?? null : null}
          onChange={(deployment) => open({ mode: 'edit', id: deployment.id, values: valuesOf(deployment) })}
          onRemove={askRemove}
        />
      )}
      {removing && (
        <RemoveQuestion
          title={removeDeploymentTitle(removing.display_name || removing.model_id)}
          description={REMOVE_DEPLOYMENT_LINE}
          refusalTestId="deployments-refusal"
          onRemove={() => remove(removing)}
          onClose={() => askRemove(null)}
        />
      )}
      {writable && target && (
        <DeploymentForm key={target.mode === 'edit' ? `edit-${target.id}` : 'add'} target={target}
          busy={api.add.isLoading || api.change.isLoading} onSave={save} onCancel={() => open(null)} onTyped={onTyped} />
      )}
      {writable && !target && (
        <Button type="button" variant="outline" size="sm" className="rounded-full" onClick={() => open({ mode: 'add', values: EMPTY_DEPLOYMENT })}>
          <Plus className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          {NAME_A_DEPLOYMENT}
        </Button>
      )}
    </section>
  )
}
