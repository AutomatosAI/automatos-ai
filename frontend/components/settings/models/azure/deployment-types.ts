/**
 * PRD-287 US-204 and US-307 — named Azure OpenAI deployments as the routes send and take them.
 *
 * - A workspace's ("Your deployments"): `/api/marketplace/llm/azure/deployments`, `workspace:manage`, only on
 *   the workspace's own Azure key with "use my key" on (`orchestrator/api/azure_deployments.py`).
 * - The install's ("This install's deployments"): `/api/models/azure/deployments`, system admins only, only
 *   while the install can call Azure itself (`orchestrator/api/install_azure_deployments.py`).
 *
 * Both take the same bodies and answer rows in the catalogue's shape (`LLMModelOut`). Every refusal carries
 * one plain sentence in `detail`, which the screens show as sent.
 */

export type DeploymentScope = 'workspace' | 'install'

export const DEPLOYMENT_PATHS: Readonly<Record<DeploymentScope, string>> = {
  workspace: '/api/marketplace/llm/azure/deployments',
  install: '/api/models/azure/deployments',
}

/** A deployment row, as far as the list reads it. `model_family` is the model it runs. */
export interface AzureDeployment {
  id: number
  /** The deployment's name as Azure shows it: never changes. */
  model_id: string
  display_name: string
  model_family: string | null
  context_window: number
}

/** `POST …/deployments`. A size is used only where the catalogue states none for that model. */
export interface DeploymentCreate {
  model_id: string
  base_model: string
  display_name?: string
  context_window?: number
}

/** `PATCH …/deployments/{id}`: which model it runs, its shown name, its size. Never its name. */
export interface DeploymentChanges {
  base_model?: string
  display_name?: string
  context_window?: number
}

/** What the form holds, as typed. */
export interface DeploymentFormValues {
  model_id: string
  base_model: string
  display_name: string
  context_window: string
}

export type DeploymentFormTarget =
  | { mode: 'add'; values: DeploymentFormValues }
  | { mode: 'edit'; id: number; values: DeploymentFormValues }

export const EMPTY_DEPLOYMENT: DeploymentFormValues = { model_id: '', base_model: '', display_name: '', context_window: '' }

/** A deployment's values in the form, to change it. */
export function valuesOf(deployment: AzureDeployment): DeploymentFormValues {
  return {
    model_id: deployment.model_id,
    base_model: deployment.model_family ?? '',
    display_name: deployment.display_name === deployment.model_id ? '' : deployment.display_name,
    context_window: '',
  }
}

/** A typed size, or undefined when none (or not a whole positive number: the server sizes it). */
function typedSize(text: string): number | undefined {
  const size = Number(text.trim())
  return text.trim() && Number.isInteger(size) && size > 0 ? size : undefined
}

export function createBody(values: DeploymentFormValues): DeploymentCreate {
  return {
    model_id: values.model_id.trim(),
    base_model: values.base_model.trim(),
    display_name: values.display_name.trim() || undefined,
    context_window: typedSize(values.context_window),
  }
}

/** Only what changed from `before`. */
export function changesBody(values: DeploymentFormValues, before: DeploymentFormValues): DeploymentChanges {
  const after = createBody(values)
  return {
    base_model: after.base_model !== before.base_model.trim() ? after.base_model : undefined,
    display_name: values.display_name.trim() !== before.display_name.trim() ? values.display_name.trim() : undefined,
    context_window: after.context_window,
  }
}
