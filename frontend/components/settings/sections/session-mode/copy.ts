/**
 * PRD-234 S4, PRD-239 S6c, PRD-293 US-411 — the words of Settings → Session mode (local edition): whether session
 * mode is on, the paired computers, pairing a new one, the default permission mode, where a folder-less ticket
 * runs, and the two folders the stack was started with.
 */

// Session mode on or off
export const STATE_TITLE = 'Session mode'
export const STATE_LINE =
  'Agents with the runtime Claude Code session are your own Claude Code, on your machine, under your own login. ' +
  'Auto files tickets for them and they work in your folders; you can open any of their sessions in the Canvas and ' +
  'type alongside. Nothing runs through an API key.'
export const STATE_LABEL = 'On this install'
export const STATE_ON = 'On'
export const STATE_OFF = 'Off'
export const OFF_LINE = 'Session mode is off on this install.'
export const OFF_HELP =
  'Add CLI_RUNTIME_ENABLED=true to .env, run make up, then come back here to pair a computer. Session mode exists in ' +
  'the local edition only.'

// The paired computers
export const HOSTS_TITLE = 'Computers'
export const HOSTS_LINE = 'The computers paired to run sessions, and the command-line tools each one offers.'
export const NO_HOSTS = 'No computer paired yet.'
/** The closed card's line (PRD-315 1.15), with `hostsSummary` (./session-mode-state.ts) for the paired ones. */
export const NO_HOSTS_SUMMARY = 'No computer paired yet'
export const NOT_RUNNING_HINT = 'A paired computer that is not running: start it with make cli-host from the repository.'

// Connect Claude Code
export const CONNECT_TITLE = 'Connect Claude Code'
export const CONNECT_LINE = 'Pair the computer that holds your repositories.'
export const CONNECT_STEPS: readonly string[] = [
  'On the machine with your repositories, run claude once and log in: that is the login every session uses.',
  'Get a pairing code here and run the command it gives you from the repository root. It installs a small host service that starts at login.',
  'The computer appears above as connected. Set your projects folder, and each agent’s workspace folder in its configuration.',
]
export const HOST_NAME_LABEL = 'Name for this machine (optional)'
export const GET_CODE = 'Get a pairing code'
/** The closed card's line for someone who may only read: there is no button to get a code. */
export const CONNECT_READ_ONLY_SUMMARY = 'How to pair a computer'
export const GETTING_CODE = 'Getting a pairing code…'
export const CODE_LINE = 'One-time code, valid for ten minutes. Run this on the machine that will run your sessions:'
export const CODE_FAILED = 'No pairing code was issued. Try again in a moment.'
export const CODE_NOTE = 'From the repository root. The computer may run sessions in your deliverables root and in your projects folder.'
export const COPY_COMMAND = 'Copy the pair command'
export const COPY_ENV_LINES = 'Copy the .env lines'
export const COPY_FAILED = 'Could not copy: select the text and copy it yourself.'

// The default permission mode
export const MODE_TITLE = 'How much a session asks before it acts'
export const MODE_LINE =
  'The same modes as Claude Code. This is the default for every session agent; an agent can pick its own ' +
  '(Agent → Model → Permission mode). In every mode sessions never push or publish, the platform’s secrets stay out ' +
  'of reach, and commands run inside the session sandbox. Questions reach you as cards on the ticket. Plan works on ' +
  'every CLI: the plan reaches you as a card, and approving it starts the work.'
export const MODE_LABEL = 'Default permission mode'

// Where a ticket runs
export const FOLDER_TITLE = 'Where a ticket runs when its agent names no folder'
export const FOLDER_LINE = 'An agent with its own workspace folder always uses that folder; this only decides for agents without one.'
export const FOLDER_LABEL = 'Default folder for tickets'
export const FOLDER_PROJECTS = 'Your projects folder'
export const FOLDER_PROJECTS_UNSET = ' (set it first)'
export const FOLDER_PROJECTS_HELP =
  'The session runs at the top of your projects folder and can reach every repository in it, and whatever a ' +
  'repository’s own scripts load.'
export const FOLDER_SESSIONS = 'A fresh folder per ticket'
export const FOLDER_SESSIONS_HELP =
  'The default. sessions/<ticket> inside your deliverables root: tickets stay apart and out of your repositories, ' +
  'and whatever the session writes there is registered as the ticket’s Deliverables. An agent that works in a ' +
  'repository names it as its folder.'

// The side column: the two folders and the login
export const PROJECTS_TITLE = 'Your projects folder'
export const PROJECTS_LINE =
  'The one folder Automatos may show and work in: your repositories, a workspace of many repos, anything Claude ' +
  'should be able to open. Each agent gets its own workspace folder inside it (Agent → Model → Workspace folder).'
export const PROJECTS_ENV_LINE =
  'It is set in .env, not here: it is a Docker mount, fixed when the containers start. Set it once:'
export const PROJECTS_AFTER =
  'then make up (remounts it) and make cli-host-install (lets the host run sessions there). The line above then says so.'
export const DELIVERABLES_TITLE = 'Your deliverables root'
export const DELIVERABLES_LINE =
  'Everything your agents write lands here: artifacts/, reports/, content/, and sessions/<ticket> for a Claude Code ' +
  'session with no folder of its own. Deliverables → Explorer, the chat’s Code mode and your sessions all show this ' +
  'one place. Put it beside your projects folder (AUTOMATOS_WORKSPACE_DIR in the .env lines).'
export const LOGIN_TITLE = 'Your own login'
export const LOGIN_LINE =
  'A session uses the unmodified claude on your machine and your own login; no credential is read, copied or set, ' +
  'and sessions never use -p. Anthropic’s terms permit signing in to the unmodified Claude Code binary with your own ' +
  'subscription and assume "ordinary, individual usage": how many sessions you run in parallel is your choice.'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Paired computers and running sessions keep working.'
