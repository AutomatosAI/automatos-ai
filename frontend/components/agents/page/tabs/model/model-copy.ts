/**
 * PRD-291 §4.4 — the Model tab's words. The note "What the choice changes" is today's, moved from the
 * Runtime section; the two runtime options are the canvas's. PRD-315 6.5: a card that opens and closes has a
 * line for while it is open; while it is closed its line is its value (`model-cards.ts`).
 */

export const MODEL_TAB_TITLE = 'Model'
export const MODEL_TAB_HINT = 'The model this agent answers with.'

export const RUNTIME_LABEL = 'Runtime'
export const RUNTIME_LINE = 'Where this agent runs.'
export const RUNTIME_API_LABEL = 'API model'
export const RUNTIME_API_HINT = "Runs on this workspace's keys or OpenRouter, in the cloud."
export const RUNTIME_SESSION_LABEL = 'Session on your machine'
export const RUNTIME_SESSION_HINT = 'Runs in your own CLI login, such as Claude Code, on your computer.'

export const NOTE_TITLE = 'What the choice changes'
export const NOTE_API_TERM = 'API model'
export const NOTE_API_TEXT =
  "runs here on the platform's keys, billed per token. It sees this workspace's documents, memory and its own " +
  'ticket, and cannot read files on your machine or look at other tickets. Best for work the platform already ' +
  'holds the inputs for: writing, summarising, answering from the knowledge base.'
export const NOTE_SESSION_TERM = 'Session'
export const NOTE_SESSION_TEXT =
  'runs on your own machine under your own CLI login, so it costs no API tokens and can read your files, run ' +
  'commands and follow work across tickets. Needs a paired host to be online. Best for building, investigating ' +
  'and anything that has to touch a repository.'

/** A stored session agent on an install where session mode is off (D19). */
export const SESSION_MODE_OFF_LINE = 'Session mode is off on this install, so this agent cannot run as a session here.'
/** The same place when the install could not be asked: it is not said to be off. */
export const SESSION_MODE_UNREAD_LINE =
  "Couldn't check whether session mode is on for this install, so the session settings are not shown."
export const MOVE_TO_API_LABEL = 'Move to an API model'
export const MOVE_TO_API_HINT = 'The agent then runs on an API model once you press Save.'

export const CLI_LABEL = 'CLI'
export const CLI_MODEL_LABEL = 'Model (optional)'
export const CLI_MODEL_PLACEHOLDER = "the CLI's default"
export const CLI_MODEL_HINT = "Blank = the CLI's default. The model must be available to your login; it is not an API model."

export const FOLDER_TITLE = 'Workspace folder'
export const FOLDER_LINE = "Where this agent's sessions start on your machine, and what they may do there."
export const FOLDER_WORKTREE_ON = 'a git worktree for each ticket'
export const FOLDER_LABEL = 'Workspace folder (absolute path on your machine, inside a folder your CLI host allows)'
export const FOLDER_PLACEHOLDER = '/Users/you/Development/your-workspace'
export const FOLDER_HINT =
  "The CLI starts here and loads this folder's instruction files (CLAUDE.md, AGENTS.md); the Canvas explorer " +
  "opens here. One repo or a whole workspace of repos, your choice. Blank = the host's default ./workspaces."
export const FOLDER_DEFAULT = "The host's default (./workspaces)"
export const FOLDER_CHECKING = 'Checking…'
export const FOLDER_CHECK_FAILED = 'Could not check this folder right now.'
export const OPEN_IN_CANVAS = 'Open in the Canvas'
export const WORKTREE_LABEL = 'Run each ticket in its own git worktree'
export const WORKTREE_HINT =
  'Your checkout stays untouched; sessions never push. Turn this off for a workspace of many repos: its own git ' +
  'tracks next to nothing, so a worktree would be empty. Your own sessions from the agent menu always run in the ' +
  'folder itself.'
export const PERMISSION_MODE_LABEL = 'Permission mode'
export const PERMISSION_MODE_DEFAULT = "The workspace's default"

export const SESSION_TOOLS_LABEL = 'Tickets for this agent can use these Automatos tools:'
/** PRD-291 §4.9a: the side column of a session agent while its session tools are read, and when that read failed. */
export const SESSION_TOOLS_LOADING = 'Loading session tools…'
export const SESSION_TOOLS_FAILED = 'Could not read the session tools right now.'
/** The card they are in, and its line while it is open. */
export const SESSION_CARD_TITLE = 'What a session can use'
export const SESSION_CARD_LINE = "The Automatos tools this agent's sessions can use, and where a session works differently."
/** The count when the install has no groups to pick from. */
export function toolCount(count: number): string {
  return count === 1 ? '1 tool' : `${count} tools`
}
/** The lines in the card that say what a session works differently on. */
export function notesToRead(count: number): string {
  return count === 1 ? '1 note to read' : `${count} notes to read`
}

/** Before a setting's value when it is what an agent has with nothing changed. */
export const DEFAULT_VALUE = 'Default'
export const ADVANCED_TITLE = 'Advanced'
export const ADVANCED_LINE = 'How varied the wording is, and how much it repeats itself.'

export const PROFILES_TITLE = 'Profiles'
export const PROFILES_LINE = 'What this agent runs with on each turn, and what it keeps as memory.'

export const ON = 'On'
export const OFF = 'Off'

/** PRD-293 D26 as the owner amended it on 18 Dec 2026: the agent's own thinking level. */
export const THINKING_LABEL = 'Thinking'
export const THINKING_AGENT_HELP = 'How long this agent reasons before it answers. A higher level costs more per answer.'
