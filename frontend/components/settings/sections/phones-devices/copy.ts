/**
 * PRD-293 US-403 — the words of Settings → Phones & devices: the person's devices, pairing a phone or a browser,
 * and the operator's answer on sending notifications through Expo's push service (PRD-266 US-005c, US-019a,
 * US-019b; PRD-277 US-601).
 */

/** What keeps working while the list could not be read. */
export const FAILED_DETAIL = 'Phones and browsers already paired keep working.'

/** The device list. */
export const DEVICES_TITLE = 'Devices'
/** Only a local install pairs browsers; a hosted or enterprise browser signs in. */
export function devicesLine(withBrowsers: boolean): string {
  const browsers = withBrowsers ? ', and the browsers paired to it' : ''
  return `The phones that use Automatos Go with this workspace${browsers}. You see your own; a workspace owner or admin sees everyone’s.`
}
export const NO_DEVICES = 'No phones or paired browsers yet.'
/** GET /devices answered 403: no person stands behind this sign-in, so it has no devices. */
export const LIST_REFUSED = 'Devices are paired to a person, and this sign-in is not one, so there are none to list.'
export const UNNAMED_DEVICE = 'Unnamed device'
export const PLATFORM_LABELS: Readonly<Record<string, string>> = { ios: 'iOS', android: 'Android', web: 'Browser' }
export const OTHER_PLATFORM = 'Device'
export const NOT_SEEN_YET = 'Not seen yet'
export const PUSH_ON = 'Push on'
export const PUSH_OFF = 'Push off'
export function lastSeen(when: string): string {
  return `Last seen ${when}`
}

/** Revoke (services/mobile/devices.py revoke_device): what it does to each kind of device. */
export const REVOKE = 'Revoke'
export const REVOKE_EFFECT: Readonly<Record<string, string>> = {
  paired: 'Its next call is refused; to come back, it pairs again with a new code.',
  clerk: 'It stops getting this workspace’s notifications on that phone. Its account sign-in is not changed.',
}
export const REVOKE_EFFECT_OTHER = 'It is cut off from this workspace.'
export const REVOKE_FAILED = 'Revoking didn’t go through. Try again in a moment.'
export const THIS_DEVICE = 'this device'
export function revokeLabel(name: string): string {
  return `Revoke ${name}`
}
export function revokeTitle(name: string): string {
  return `Revoke ${name}?`
}

/** Why push is off, as push_disabled_reason records it (services/push/fanout.py, services/mobile/devices.py). */
export const PUSH_OFF_REASONS: Readonly<Record<string, string>> = {
  DeviceNotRegistered: 'The phone no longer has the app (Expo reported it)',
  token_moved: 'Moved to this phone’s newer sign-in',
  device_revoked: 'Revoked',
}
export const PUSH_SWITCH_TEXT = 'Notifications'
export function pushSwitchLabel(name: string): string {
  return `${PUSH_SWITCH_TEXT} on ${name}`
}
export const PUSH_TOKEN_MISSING_LINE = 'Open Automatos Go on this phone to turn notifications on'
export const PUSH_CHANGE_FAILED = 'The switch didn’t change. Try again in a moment.'

/** Pair a phone (local in paired mode; enterprise while the install lets people pair). */
export const PAIR_PHONE_TITLE = 'Pair a phone'
export const PAIR_PHONE_LINE = 'A one-time code pairs Automatos Go on a phone to you, in this workspace. It works once, for ten minutes.'
export const GET_CODE = 'Get a pairing code'
export const GET_NEW_CODE = 'Get a new code'
export const GETTING_CODE = 'Getting a code…'
export const MINT_FAILED = 'Couldn’t get a pairing code'
export const CODE_EXPIRED = 'This code has expired. Get a new one.'
export const SCAN_LINE = 'Scan the QR code with the phone, or enter this code in Automatos Go on it. It works once.'
export const LINK_LINE = 'Pairing link (it carries this install’s API address and the code):'
export const COPY_CODE = 'Copy the code'
export const COPY_LINK = 'Copy the pairing link'
export const COPY_REFUSED = 'This browser won’t copy from here: select the link and copy it.'
export const CODE_COPY_REFUSED = 'This browser won’t copy from here: select the code and copy it.'
export function expiresIn(countdown: string): string {
  return `Expires in ${countdown}`
}

/** Pair a browser (local in paired mode only). */
export const PAIR_BROWSER_TITLE = 'Pair a browser'
export const PAIR_BROWSER_BEFORE = 'In paired mode every browser pairs too. Open'
export const THIS_WEB_APP = 'this web app'
export const PAIR_BROWSER_AFTER = 'in the other browser: it asks for a code. Get one with Pair a phone and enter it there, with a name for that browser.'

/** The operator's answer on Expo's push service (US-019a): asked once before the first code, and a switch. */
export const PUSH_CONSENT_QUESTION = 'Send notifications to phones through Expo’s push service?'
export const PUSH_CONSENT_EXPLAINED =
  'Expo relays each notification to the phone. A question’s text travels in it unless this workspace redacts questions.'
export const YES = 'Yes'
export const NOT_NOW = 'Not now'
export const ANSWER_FAILED = 'Couldn’t save your answer. Try again.'
export const CONSENT_TITLE = 'Phone notifications'
export const CONSENT_LINE = 'Whether this install sends notifications to phones. Asked once, before the first pairing code.'
export const PUSH_CONSENT_SWITCH_LABEL = 'Send notifications through Expo’s push service'
export const CONSENT_READING = 'Reading this install’s answer…'
export const CONSENT_UNREADABLE = 'Couldn’t read this install’s answer right now.'
/** The route answered 403: in enterprise only an install admin signed in to Automatos decides it. */
export const CONSENT_REFUSED = 'Only an install admin signed in to Automatos can change this.'
