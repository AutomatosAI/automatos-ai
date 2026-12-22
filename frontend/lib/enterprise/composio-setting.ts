/**
 * Whether the enterprise web server may let the browser load Composio app logos from
 * https://logos.composio.dev, read from ENTERPRISE_CALLS_COMPOSIO when the server runs
 * (never a NEXT_PUBLIC_* variable: those are fixed when the image is built).
 *
 * The API reads the same setting to decide whether the install may call Composio
 * (orchestrator/core/editions.py); off by default in enterprise. It is read the way
 * the API reads it: trimmed and lower-cased, on for 1, true, yes or on, off for 0, false,
 * no, off or unset. Any other value is refused at start-up (start-up.ts), naming the
 * setting, never its value.
 */
import { parseEnterpriseSwitch, type EnterpriseSwitch } from './cloud-sync-setting'

/** The setting's name: the API's own. */
export const COMPOSIO_SETTING = 'ENTERPRISE_CALLS_COMPOSIO'

export const COMPOSIO_REFUSED =
  `${COMPOSIO_SETTING} must be true or false (or 1/0, yes/no, on/off), as the API reads it: ` +
  'the web app allows Composio app logos in its content security policy only while Composio is on.'

export type ComposioSwitch = EnterpriseSwitch

/** Whether `raw` switches Composio on, or the refusal when it is not a switch form. */
export function parseComposio(raw: string | undefined): ComposioSwitch {
  return parseEnterpriseSwitch(raw, COMPOSIO_REFUSED)
}
