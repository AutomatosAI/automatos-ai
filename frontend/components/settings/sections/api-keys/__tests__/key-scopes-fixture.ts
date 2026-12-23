/**
 * PRD-299 US-204 — an answer of `GET /api/api-keys/scopes` (orchestrator/services/key_scope_choices.py) for the key
 * screen's tests: a few categories, as the route shapes them. The scopes and words here are the test's own data,
 * never the form's: the form shows whatever the route answers.
 */
import type { KeyScopeAction, KeyScopeChoice, KeyScopeChoices } from '@/components/settings/api-keys/api-key-types'

export const KEY_SCOPES_URL = '/api/api-keys/scopes'

function action(name: string, level: KeyScopeAction['level'] = 'read', waits = false): KeyScopeAction {
  return { name, description: `Does ${name}.`, level, waits_for_a_person: waits }
}

function scope(
  value: string, label: string, access: 'read' | 'write', actions: KeyScopeAction[] = [], tools: KeyScopeAction[] = [],
): KeyScopeChoice {
  return { scope: value, label, description: `What ${label} lets a key do.`, access, actions, tools }
}

export const TASKS_WRITE_DESCRIPTION = 'What Tasks: Write lets a key do.'

export function scopeChoices(enabled = true): KeyScopeChoices {
  return {
    categories: [
      { category: 'chat', label: 'Chat', scopes: [scope('chat', 'Chat', 'write')] },
      {
        category: 'agents', label: 'Agents', scopes: [
          scope('agents:read', 'Agents: Read', 'read', [action('platform_list_agents'), action('platform_get_agent')]),
          scope('agents:chat', 'Agents: Chat', 'write'),
          scope('agents:write', 'Agents: Write', 'write', [
            action('platform_create_agent', 'write'),
            action('platform_delete_agent', 'destructive', true),
            action('platform_configure_agent_heartbeat', 'write', true),
          ]),
        ],
      },
      {
        category: 'tasks', label: 'Tasks', scopes: [
          scope('tasks:read', 'Tasks: Read', 'read', [action('platform_list_tasks')]),
          scope('tasks:write', 'Tasks: Write', 'write', [action('platform_create_task', 'write')]),
        ],
      },
      { category: 'reports', label: 'Reports', scopes: [scope('reports:write', 'Reports: Write', 'write')] },
      { category: 'mcp', label: 'MCP', scopes: [scope('mcp:connect', 'MCP: Connect', 'read')] },
      { category: 'approvals', label: 'Approvals', scopes: [scope('approvals:read', 'Approvals: Read', 'read')] },
    ],
    presets: [
      { id: 'read_everything', scopes: ['mcp:connect', 'agents:read', 'tasks:read', 'approvals:read'] },
      {
        id: 'read_and_write',
        scopes: ['mcp:connect', 'agents:read', 'agents:chat', 'agents:write', 'tasks:read', 'tasks:write', 'approvals:read'],
      },
    ],
    mcp: { enabled, path: '/api/v1/mcp', scope: 'mcp:connect' },
  }
}

/** The server-key scopes the form lists beyond the common ones, in the answer's order. */
export const SERVER_ONLY_LABELS = [
  'Agents: Chat', 'Agents: Write', 'Tasks: Read', 'Tasks: Write', 'Reports: Write', 'Approvals: Read',
]
