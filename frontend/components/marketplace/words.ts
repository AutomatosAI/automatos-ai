/**
 * PRD-315 8.4: the Marketplace has one pair of words. A thing is added to a workspace, and removed from it, whatever
 * it is: an agent, a Playbook, a package, a plugin or a skill. Switching a plugin or a skill on for one agent is
 * another act, on the agent's own page. The Themes tab's words are in themes/listing-format.ts.
 */
export const ADD_LABEL = 'Add to Workspace'
export const ADDING_LABEL = 'Adding...'
export const ADDED_LABEL = 'Added'
export const REMOVE_LABEL = 'Remove from Workspace'
/** Over the list of what is already here. */
export const IN_WORKSPACE = 'Added to Workspace'

const THOUSAND = 1000
const MILLION = 1000000

/** Beside the number of workspaces that added a plugin. */
export const ADDED_BY_WORKSPACES = 'Added by workspaces'

/** The name of an add button that is only an icon: "Add Ledger Helper". */
export function addNamed(name: string): string {
  return `Add ${name}`
}

/** The name of a remove button that is only an icon: "Remove PDF". */
export function removeNamed(name: string): string {
  return `Remove ${name}`
}

/** 950, "1.5k", "2.0M". */
export function shortCount(count: number): string {
  if (count >= MILLION) return `${(count / MILLION).toFixed(1)}M`
  if (count >= THOUSAND) return `${(count / THOUSAND).toFixed(1)}k`
  return count.toString()
}

/** How often a listing was added, over every workspace: "Added 42 times", "Added once", "Not added yet". */
export function addedTimes(count: number | null | undefined): string {
  if (!count) return 'Not added yet'
  return count === 1 ? 'Added once' : `Added ${shortCount(count)} times`
}

/** The toast after an add. */
export function addedToast(kind: string, name: string) {
  return { title: `${kind} added`, description: `${name} is now in your workspace.` }
}

/** The toast when it was here already. */
export function alreadyAddedToast(name: string) {
  return { title: 'Already added', description: `${name} is already in your workspace.` }
}

/** The toast after a remove. */
export function removedToast(kind: string, name: string) {
  return { title: `${kind} removed`, description: `${name} is no longer in your workspace.` }
}
