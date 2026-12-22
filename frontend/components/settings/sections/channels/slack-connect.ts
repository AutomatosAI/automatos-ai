/**
 * PRD-314: the two requests of "Add to Slack" and the words around them. The button asks for Slack's address
 * and sends the browser there; the page Slack returns to (`/tools/slack/callback`) gives the code back. Both
 * may ask the person to confirm it is them first, so both are called through `useStepUp`.
 */
import { apiClient } from '@/lib/api-client'
import { settingsSectionHref } from '@/lib/settings/sections'

import { OPEN_PARAM } from './copy'

export const SLACK_START_PATH = '/api/channels/slack/oauth/start'
export const SLACK_CALLBACK_PATH = '/api/channels/slack/oauth/callback'

/** The query parameter the return page says "cancelled" with, on Settings, Channels. */
export const SLACK_PARAM = 'slack'
export const SLACK_CANCELLED = 'cancelled'

export interface SlackStart {
  readonly authorize_url: string
}

export interface SlackConnected {
  readonly id: string
  readonly team: string
  readonly reconnected: boolean
}

export function startSlackConnect(): Promise<SlackStart> {
  return apiClient.post<SlackStart>(SLACK_START_PATH)
}

export function finishSlackConnect(code: string, state: string): Promise<SlackConnected> {
  return apiClient.post<SlackConnected>(SLACK_CALLBACK_PATH, { code, state })
}

export function slackCancelledHref(): string {
  return settingsSectionHref('channels', { params: { [SLACK_PARAM]: SLACK_CANCELLED } })
}

export function slackConnectedHref(channelId: string): string {
  return settingsSectionHref('channels', { params: { [OPEN_PARAM]: channelId } })
}

// ===== Words =====
export const ADD_TO_SLACK = 'Add to Slack'
export const OPENING_SLACK = 'Opening Slack…'
export const ADD_TO_SLACK_LINE = 'Choose your Slack workspace and press Allow. There is nothing to copy or paste.'
export const ADD_TO_SLACK_READS = 'Automatos reads messages that mention it and direct messages, never whole channels.'
export const OWN_APP_LINE = 'Or connect your own Slack app: fill in what Slack gave you, then connect.'
export const CANCELLED_NOTE = 'Slack was not connected. Nothing was saved.'
export const REMOVED_IN_SLACK = 'Automatos was removed in Slack. Use Add to Slack to connect it again.'
export const SLACK_APP_LABEL = 'Slack app'
export const SLACK_APP_VALUE = 'Connected with Add to Slack'

export const CONNECTING_TITLE = 'Connecting Slack'
export const CONNECTING_LINE = 'This takes a few seconds.'
export const NOT_CONNECTED_TITLE = 'Slack is not connected'
export const INCOMPLETE_ANSWER = 'Slack did not complete the connection. Nothing was saved.'
export const TRY_AGAIN = 'Try again'
export const BACK_TO_CHANNELS = 'Back to Channels'
