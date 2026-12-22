/**
 * PRD-315 5.7 — the words for what Auto's tools do: data only, read by ./tool-words.ts, which says them for a call in
 * its state. A tool that is not listed still reads as words (its name's own verb and thing), so a line is added here
 * only where that would read badly.
 */

/** A thing done, as a person would say it: the verb in its base form ("look up"), and what it is done to. */
export type Phrase = readonly [verb: string, thing: string]

/** Tools whose name says how they run and not what they did: the action is in the call's input. */
export const WRAPPERS: Readonly<Record<string, Phrase>> = Object.freeze({
  platform_execute: ['use', 'an Automatos tool'],
  composio_execute: ['use', 'a connected app'],
})

/** By the tool's name, without the platform's prefix. */
export const PHRASES: Readonly<Record<string, Phrase>> = Object.freeze({
  // Tickets and the board
  create_task: ['create', 'a ticket'],
  assign_task: ['assign', 'a ticket'],
  update_task: ['update', 'a ticket'],
  update_task_status: ['update', 'a ticket'],
  delete_task: ['delete', 'a ticket'],
  get_task: ['read', 'a ticket'],
  list_tasks: ['list', 'tickets'],
  wait_for_task: ['wait for', 'a ticket'],
  link_report_to_task: ['link', 'a report to a ticket'],
  board_snapshot: ['check', 'the board'],
  board_summary: ['check', 'the board'],
  // Scheduled work keeps its own word: it is not a ticket until it runs
  schedule_task: ['schedule', 'a task'],
  cancel_scheduled_task: ['cancel', 'a scheduled task'],
  list_scheduled_tasks: ['list', 'scheduled tasks'],
  update_scheduled_task_status: ['update', 'a scheduled task'],
  // Agents
  fleet_status: ['check', 'your agents'],
  list_agents: ['list', 'your agents'],
  get_agent: ['look up', 'an agent'],
  find_agent: ['look for', 'the right agent'],
  recommend_agent: ['look for', 'the right agent'],
  ask_agent: ['ask', 'an agent'],
  create_agent: ['create', 'an agent'],
  update_agent: ['update', 'an agent'],
  assign_skill_to_agent: ['give', 'an agent a skill'],
  assign_tool_to_agent: ['give', 'an agent a tool'],
  assign_plugin_to_agent: ['give', 'an agent a plugin'],
  unassign_skill_from_agent: ['remove', 'a skill from an agent'],
  unassign_tool_from_agent: ['remove', 'a tool from an agent'],
  // Documents and Knowledge
  search_knowledge: ['search', 'your documents'],
  semantic_search: ['search', 'your documents'],
  search_documents: ['search', 'your documents'],
  search_multimodal: ['search', 'your documents'],
  grep_documents: ['search', 'your documents'],
  search_images: ['search', 'the images in your documents'],
  search_tables: ['search', 'the tables in your documents'],
  search_formulas: ['search', 'the formulas in your documents'],
  read_document: ['read', 'a document'],
  list_documents: ['list', 'your documents'],
  upload_document: ['add', 'a document'],
  generate_document: ['write', 'a document'],
  add_deliverable_to_knowledge: ['add', 'a Deliverable to your Knowledge'],
  remove_deliverable_from_knowledge: ['remove', 'a Deliverable from your Knowledge'],
  query_graph: ['search', 'the Knowledge Graph'],
  build_knowledge_graph: ['build', 'the Knowledge Graph'],
  graph_stats: ['check', 'the Knowledge Graph'],
  graph_impact: ['search', 'the Knowledge Graph'],
  graph_neighbors: ['search', 'the Knowledge Graph'],
  graph_path: ['search', 'the Knowledge Graph'],
  graph_communities: ['search', 'the Knowledge Graph'],
  graph_search_nodes: ['search', 'the Knowledge Graph'],
  // Databases
  query_database: ['look in', 'your database'],
  smart_query_database: ['look in', 'your database'],
  query_data: ['look in', 'your database'],
  // Memory and past chats
  get_memories: ['check', 'memory'],
  search_memories: ['search', 'memory'],
  search_memory: ['search', 'memory'],
  browse_memories: ['check', 'memory'],
  store_memory: ['save', 'a memory'],
  delete_memory: ['delete', 'a memory'],
  search_chat_history: ['search', 'your past chats'],
  resume_context: ['look up', 'where you left off'],
  // Code
  search_codebase: ['search', 'your code'],
  codegraph_search: ['search', 'your code'],
  codegraph_get_symbol: ['read', 'your code'],
  codegraph_call_graph: ['read', 'your code'],
  codegraph_dependencies: ['read', 'your code'],
  codegraph_architecture: ['read', 'your code'],
  codegraph_index: ['index', 'your code'],
  codegraph_reindex: ['index', 'your code'],
  codegraph_list_projects: ['list', 'your code projects'],
  codegraph_delete_project: ['delete', 'a code project'],
  // Workspace files and commands
  workspace_exec: ['run', 'a command'],
  execute_command: ['run', 'a command'],
  bash: ['run', 'a command'],
  workspace_git: ['run', 'a Git command'],
  workspace_read_file: ['read', 'a file'],
  read_file: ['read', 'a file'],
  workspace_write_file: ['write', 'a file'],
  write_file: ['write', 'a file'],
  workspace_grep: ['search', 'your files'],
  workspace_list_dir: ['list', 'your files'],
  list_directory: ['list', 'your files'],
  create_directory: ['create', 'a folder'],
  workspace_html_to_png: ['make', 'an image of a page'],
  workspace_get_public_url: ['make', 'a link to a file'],
  // The web, apps and tools
  web_search: ['search', 'the web'],
  web_fetch: ['read', 'a web page'],
  find_tools: ['look for', 'the right tool'],
  my_actions: ['list', 'the available actions'],
  list_connected_apps: ['check', 'your connected apps'],
  connect_app: ['connect', 'an app'],
  disconnect_app: ['disconnect', 'an app'],
  // Missions, Playbooks and dashboards
  create_mission: ['create', 'a Mission'],
  create_playbook: ['create', 'a Playbook'],
  execute_playbook: ['start', 'a Playbook'],
  compose_dashboard: ['build', 'a dashboard'],
  draft_dashboard: ['draft', 'a dashboard'],
  show_dashboard_tile: ['show', 'a chart'],
  // People
  ask_human: ['ask', 'a person'],
  notify_owner: ['message', 'the owner'],
  send_notification: ['send', 'a notification'],
  offer_replies: ['suggest', 'replies'],
  reply_to_ask: ['reply', 'to a question'],
  submit_report: ['write', 'a report'],
})

/** Verbs a tool's name starts with that a person would not say. */
export const PLAIN_VERBS: Readonly<Record<string, string>> = Object.freeze({
  get: 'read',
  fetch: 'read',
  retrieve: 'read',
  query: 'look in',
  execute: 'run',
  trigger: 'start',
  patch: 'update',
  insert: 'add',
  append: 'add',
  grep: 'search',
  browse: 'look through',
})

/** The other verbs a tool's name can start with; a word that is not here is a thing, not something done. */
export const VERBS: ReadonlySet<string> = new Set([
  'acknowledge', 'add', 'analyze', 'approve', 'archive', 'ask', 'assign', 'build', 'cancel', 'change', 'check', 'close',
  'compose', 'configure', 'connect', 'copy', 'create', 'delete', 'disconnect', 'download', 'draft', 'erase', 'export',
  'find', 'generate', 'import', 'index', 'install', 'invite', 'label', 'link', 'list', 'load', 'make', 'merge', 'move',
  'notify', 'offer', 'open', 'pause', 'plan', 'post', 'propose', 'publish', 'read', 'recommend', 'record', 'refresh',
  'reject', 'remove', 'render', 'replan', 'reply', 'reprocess', 'rerun', 'restore', 'resume', 'revoke', 'run', 'save',
  'scan', 'schedule', 'scrape', 'search', 'send', 'set', 'share', 'show', 'start', 'stop', 'store', 'submit', 'suggest',
  'try', 'uninstall', 'update', 'upload', 'validate', 'write',
])

/** Endings of a name that is a thing to look at ("workspace_stats"), so the line says it was checked. */
export const CHECKED_ENDINGS: ReadonlySet<string> = new Set(['status', 'stats', 'summary', 'history', 'snapshot'])

/** [while it runs, once done], for verbs that do not follow the spelling rules. */
export const IRREGULAR_VERBS: Readonly<Record<string, readonly [string, string]>> = Object.freeze({
  build: ['building', 'built'],
  cancel: ['cancelling', 'cancelled'],
  find: ['finding', 'found'],
  give: ['giving', 'gave'],
  label: ['labelling', 'labelled'],
  make: ['making', 'made'],
  plan: ['planning', 'planned'],
  read: ['reading', 'read'],
  replan: ['replanning', 'replanned'],
  rerun: ['rerunning', 'reran'],
  run: ['running', 'ran'],
  scan: ['scanning', 'scanned'],
  send: ['sending', 'sent'],
  set: ['setting', 'set'],
  show: ['showing', 'showed'],
  stop: ['stopping', 'stopped'],
  submit: ['submitting', 'submitted'],
  write: ['writing', 'wrote'],
})

/** Words inside a tool's name that a person knows by another word, or by capitals. */
export const PLAIN_WORDS: Readonly<Record<string, string>> = Object.freeze({
  api: 'API',
  csv: 'CSV',
  deliverable: 'Deliverable',
  deliverables: 'Deliverables',
  git: 'Git',
  html: 'HTML',
  id: 'ID',
  kpi: 'KPI',
  llm: 'model',
  llms: 'models',
  mission: 'Mission',
  missions: 'Missions',
  pdf: 'PDF',
  playbook: 'Playbook',
  playbooks: 'Playbooks',
  rag: 'document search',
  sla: 'service level',
  sql: 'SQL',
  task: 'ticket',
  tasks: 'tickets',
  url: 'link',
})

/** A connected app's name as the app writes it; any other is its own first letter in capitals. */
export const APP_NAMES: Readonly<Record<string, string>> = Object.freeze({
  github: 'GitHub',
  googlecalendar: 'Google Calendar',
  googledocs: 'Google Docs',
  googledrive: 'Google Drive',
  googlesheets: 'Google Sheets',
  hubspot: 'HubSpot',
  linkedin: 'LinkedIn',
  microsoftteams: 'Microsoft Teams',
  onedrive: 'OneDrive',
  whatsapp: 'WhatsApp',
  youtube: 'YouTube',
})

/** Where a reply's words came from, for the small label under it (its saved `source`). */
export const SOURCE_WORDS: Readonly<Record<string, string>> = Object.freeze({
  rag: 'Searched your documents',
  semantic: 'Searched your documents',
  codegraph: 'Searched your code',
  database: 'Looked in your database',
  llm: 'From the model',
})
