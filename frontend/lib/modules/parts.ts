/**
 * PRD-288 Wave 1 — a module's parts in words (§9.1): the socket each fills, its form, and why a part
 * is left out. A socket or form this list does not know is shown as the server names it.
 */
import type { ModulePart } from './types'

const SOCKET_LABELS: Readonly<Record<string, string>> = {
  theme: 'Theme',
  'marketplace-item': 'Marketplace item',
  'partner-pack': 'Partner pack',
  'signal-source': 'Signal source',
  'fix-template': 'Fix template',
  adapter: 'Adapter',
  'metric-source': 'Metric source',
  records: 'Records',
  screens: 'Screens',
  service: 'Service',
  rooms: 'Room kinds',
  toolset: 'Toolset',
  workflows: 'Workflows',
}

const FORM_LABELS: Readonly<Record<string, string>> = {
  data: 'data',
  service: 'its own service',
  'built-in': 'built in',
}

/** "Records · data": the socket a part fills and its form. */
export function partTitle(part: Pick<ModulePart, 'socket' | 'form'>): string {
  const socket = SOCKET_LABELS[part.socket] ?? part.socket
  const form = FORM_LABELS[part.form] ?? part.form
  return `${socket} · ${form}`
}

/** Why a part is left out, or null for a part that is in. */
export function leftOutSentence(part: Pick<ModulePart, 'left_out_for'>): string | null {
  return part.left_out_for ? `Left out until the module ${part.left_out_for} is on this install.` : null
}
