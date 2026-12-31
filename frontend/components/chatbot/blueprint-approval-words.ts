/**
 * What saying yes to an automation's approval card does, in plain words. What happens to the app itself depends on how its production
 * environment is deployed, so the server says that (`rollout_of` in `build_to_approve.py`).
 */
import type { BlueprintApprovalCardPayload } from '@/lib/api/pdlc-blueprints'

const COMPOSIO_ACTION = /^composio\.([a-z0-9_]+)\.([a-z0-9_]+)$/i

export const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)

/** `composio.gmail.gmail_send_email` → `uses Gmail to send email`. Anything else keeps its own name. */
export function sayAction(connectorAction: string): string {
  const [, app, action] = COMPOSIO_ACTION.exec(connectorAction) ?? []
  if (!app || !action) return `runs ${connectorAction}`
  const verb = action.toLowerCase().startsWith(`${app.toLowerCase()}_`) ? action.slice(app.length + 1) : action
  return `uses ${capital(app)} to ${verb.replace(/_/g, ' ').toLowerCase()}`
}

export function sayWhatItTurnsOn(card: BlueprintApprovalCardPayload): string {
  return `This turns on the automation that goes with ${card.app_name}, in production: when ${card.trigger_event} happens, it ${sayAction(card.connector_action)}.`
}

/** The app an automation acts in, when it is one that is connected under Tools & Integrations. */
export function connectedAppOf(connectorAction: string): string | null {
  return COMPOSIO_ACTION.exec(connectorAction)?.[1] ?? null
}

/** The card only knows that it was turned on in staging, not whether anybody tried it there, so that is all this says. */
export function sayStaging({ stg_verified }: BlueprintApprovalCardPayload): string {
  return stg_verified
    ? 'It was turned on in staging. That does not say whether anybody tried it there.'
    : 'It was not turned on in staging yet.'
}

export function sayChecks(passed: boolean): string {
  return passed ? 'The checks and the review of the change passed.' : 'The checks and the review of the change have not all passed.'
}

export function sayConnection({ connector_action, connection_ready }: BlueprintApprovalCardPayload): string {
  const app = connectedAppOf(connector_action)
  const name = app ? capital(app) : 'The app this automation uses'
  return connection_ready ? `${name} is connected, with permission to act.` : `${name} is not connected with permission to act.`
}

/** `redact_fields` hides them where a delivery's message is shown (`preview_payload` in `webhook_profiles.py`), not from the automation. */
export function sayHidden(fields: readonly string[]): string {
  if (fields.length === 0) return 'No personal details were named to be hidden in the delivery receipts.'
  const names = fields.map((field) => field.replace(/[._]+/g, ' ').trim()).join(', ')
  return `Hidden in the delivery receipts: ${names}. The automation itself still uses them.`
}

/** On, replaced or failed: there is nothing left to say yes to. */
export function isSettled(status: string): boolean {
  return ['active', 'superseded', 'failed'].includes(status.toLowerCase())
}

export function sayApprove({ app_rollout }: BlueprintApprovalCardPayload): string {
  return app_rollout === 'deploys_now' ? 'Approve automation and deploy app' : 'Approve automation'
}

export const SOMEONE_ELSE =
  'This workspace wants a second person here: whoever made the change, or set up or staged this automation, cannot approve it.'
