/**
 * What saying yes to an automation's approval card does, in plain words. The card approves the automation; what happens to the app
 * itself depends on how its production environment is deployed (`_create_prod_promotion` in `blueprint_lifecycle.py`).
 */
import type { BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'

const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)

/** `composio.gmail.gmail_send_email` → `uses Gmail to send email`. Anything else keeps its own name. */
export function sayAction(connectorAction: string): string {
  const [, app, action] = /^composio\.([a-z0-9_]+)\.([a-z0-9_]+)$/i.exec(connectorAction) ?? []
  if (!app || !action) return `runs ${connectorAction}`
  const verb = action.toLowerCase().startsWith(`${app.toLowerCase()}_`) ? action.slice(app.length + 1) : action
  return `uses ${capital(app)} to ${verb.replace(/_/g, ' ').toLowerCase()}`
}

export function sayWhatItTurnsOn(card: BlueprintApprovalCardPayload): string {
  return `This turns on the automation that goes with ${card.app_name}, in production: when ${card.trigger_event} happens, it ${sayAction(card.connector_action)}.`
}

export function sayWhatTheAppDoes({ app_name, app_rollout }: BlueprintApprovalCardPayload): string {
  switch (app_rollout) {
    case 'deploys_now':
      return `It also puts this build of ${app_name} into production right away.`
    case 'pull_request':
      return `It also opens a pull request that puts this build of ${app_name} into production. The app itself changes when that is merged.`
    case 'record_only':
      return `It does not release ${app_name} itself. For that, use Promote under the app’s Environments.`
    default:
      return `It also starts a promotion of this build of ${app_name} to production, which can release the app itself.`
  }
}

export function sayApprove({ app_rollout }: BlueprintApprovalCardPayload): string {
  return app_rollout === 'deploys_now' ? 'Approve automation and deploy app' : 'Approve automation'
}

export const SOMEONE_ELSE =
  'This workspace wants a second person here: whoever made the change, or set up or staged this automation, cannot approve it.'
