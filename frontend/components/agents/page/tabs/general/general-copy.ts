/**
 * PRD-291 §4.3 — the General tab's words and its few fixed values. Moved from the Configure popup's General
 * tab, the Details popup's Overview and its Share to Marketplace box, and the create wizard's Marketplace note.
 */

// About this agent
export const ABOUT_HEADING = 'About this agent'
export const NAME_LABEL = 'Agent name'
export const NAME_REQUIRED_HINT = 'Required'
export const NAME_PLACEHOLDER = 'Enter agent name'
export const JOB_TITLE_LABEL = 'Job title'
export const JOB_TITLE_PLACEHOLDER = 'e.g. Lead Intelligence, Code Watchdog, Memory Keeper'
export const JOB_TITLE_HELP = 'Short role label shown under the agent’s name on the Roster card.'
export const JOB_TITLE_MAX = 120
export const DESCRIPTION_LABEL = 'Description'
export const DESCRIPTION_PLACEHOLDER = 'Enter agent description'
export const DESCRIPTION_ROWS = 3
export const CATEGORY_LABEL = 'Category'
export const CATEGORY_PLACEHOLDER = 'Select category…'
export const TAGS_LABEL = 'Tags'
export const TAGS_PLACEHOLDER = 'Add a tag'
export const TAGS_HELP = 'Lightweight keywords that describe the agent’s strengths. Press Enter or a comma to add one.'
export const CHANGED = 'Changed'
export { NOT_SET } from '@/components/shared/page/page-copy'

export function removeTagLabel(tag: string): string {
  return `Remove tag ${tag}`
}

// Facts
export const FACTS_HEADING = 'Facts'
export const TYPE_LABEL = 'Type'
export const CREATED_LABEL = 'Created'
export const UPDATED_LABEL = 'Last updated'
export const AGENT_ID_LABEL = 'Agent ID'
export const COPY = 'Copy'
export const COPY_ID_LABEL = 'Copy agent ID'
export const ID_COPIED = 'Agent ID copied'
export const ID_NOT_COPIED = 'The agent ID could not be copied.'

// Share to Marketplace (asks once, in place)
export const SHARE_HEADING = 'Share to Marketplace'
export const SHARE_BODY =
  'Shares a copy of this agent to the Marketplace, where other workspaces can find and install it. This agent stays in your workspace, and you are credited as its creator.'
export const SHARE_APPROVAL =
  'Trusted creators (5+ approved items) are published at once. New contributors go through a quick review.'
export const SHARE_ACTION = 'Share to Marketplace'
export const SHARE_CONFIRM = 'Share'
export const SHARING = 'Sharing…'
export const CANCEL = 'Cancel'

export function shareQuestion(name: string): string {
  return `Share ${name} to the Marketplace?`
}

/**
 * The Marketplace icon the Details popup sent with a share, by the agent's stored type (moved as it was);
 * any other type sends the default.
 */
export const SHARE_ICONS: Readonly<Record<string, string>> = {
  code_architect: '🏗️',
  security_expert: '🛡️',
  performance_optimizer: '⚡',
  data_analyst: '📊',
  infrastructure_manager: '☁️',
  custom: '🤖',
}
export const DEFAULT_SHARE_ICON = '🤖'

// Rooms (PRD-289)
export const ROOMS_HEADING = 'Rooms'
export const ROOMS_HELP = 'The rooms this agent is a member of, among the rooms you are in. Members are managed from the room.'
export const ROOMS_LOADING = 'Loading the rooms…'
export const ROOMS_EMPTY = 'This agent is not in any of your rooms.'
export const ROOMS_FAILED = 'The rooms could not be loaded.'

export function roomMembersLine(memberCount: number): string {
  return `${memberCount} ${memberCount === 1 ? 'member' : 'members'}`
}

// Delete agent
export const DELETE_HEADING = 'Delete agent'
export const DELETE_ACTION = 'Delete agent'

export function deleteBody(name: string): string {
  return `Removes ${name}, its settings, Heartbeat and history. This action cannot be undone.`
}
