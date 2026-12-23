/**
 * PRD-287 US-204 and US-307 — the words of "Your deployments" and "This install's deployments". The
 * server's refusals are shown as sent; these are the labels.
 */

export const YOUR_DEPLOYMENTS = 'Your deployments'
export const YOUR_DEPLOYMENTS_DESCRIPTION =
  'On Azure a model is called by the name of your deployment. Name each one and say which model it runs.'
export const INSTALL_DEPLOYMENTS = 'This install’s deployments'
export const INSTALL_DEPLOYMENTS_DESCRIPTION =
  'Deployments on this install’s own Azure key. Every workspace of the install can choose them. ' +
  'The name is shown to every workspace on this install, so it should not carry a customer’s or a project’s private name.'
export const NO_DEPLOYMENTS = 'No deployment named yet.'
export const LOADING_DEPLOYMENTS = 'Loading deployments…'
export const DEPLOYMENTS_FAILED = 'The deployments could not be loaded.'
export const NAME_A_DEPLOYMENT = 'Name a deployment'
export const NOT_ON_OWN_KEY =
  'Deployments are named on this workspace’s own Azure OpenAI key. Add your key above and switch Use my key on to name one.'

// The form
export const FIELD_NAME = 'Deployment name'
export const FIELD_NAME_HINT = 'As Azure shows it. It cannot be changed later.'
export const FIELD_MODEL = 'Which model it runs'
export const FIELD_MODEL_HINT = 'For example gpt-4o. Its size and price are borrowed from that model.'
export const FIELD_SHOWN_NAME = 'Shown name (optional)'
export const FIELD_SIZE = 'Size in tokens (optional)'
export const FIELD_SIZE_HINT = 'Used only when the model has no published size.'
export const CHOOSE_FROM_LIST = 'Choose from the list'
export const SAVE_DEPLOYMENT = 'Save'
export const CANCEL = 'Cancel'

export function runsModel(model: string): string {
  return `runs ${model}`
}

export function deploymentNamed(name: string): string {
  return `${name} named`
}

export function deploymentSaved(name: string): string {
  return `${name} saved`
}

export function deploymentRemoved(name: string): string {
  return `${name} removed`
}

// The question Remove asks
export const REMOVE_DEPLOYMENT_LINE =
  'Agents can no longer be given it. The deployment on Azure is not touched, and you can name it here again.'

export function removeDeploymentTitle(name: string): string {
  return `Remove ${name}?`
}
