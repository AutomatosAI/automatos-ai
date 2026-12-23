/**
 * PRD-288 D24 — the sentence "Add a module" shows when the server refuses a package.
 *
 * The package check answers a 422 or a 409 whose `detail` is one sentence (orchestrator/api/module_packages.py),
 * shown as it is through `themeErrorMessage`. A 422 from the request's own checks (FastAPI's validation) has a
 * list as its `detail`: its items' `msg` are joined into one line, or, with none, a fixed sentence is shown,
 * never the raw list. `themeErrorMessage` itself is left as the themes use it.
 */
import { themeErrorMessage } from '@/lib/theme-host/api'

import { PACKAGE_REQUEST_REFUSED } from './labels'

const MESSAGE_SEPARATOR = '; '

function detailOf(error: unknown): unknown {
  const body = typeof error === 'object' && error !== null ? (error as { body?: unknown }).body : undefined
  return typeof body === 'object' && body !== null ? (body as { detail?: unknown }).detail : undefined
}

function messageOf(item: unknown): string | null {
  const msg = typeof item === 'object' && item !== null ? (item as { msg?: unknown }).msg : undefined
  return typeof msg === 'string' && msg.trim() !== '' ? msg.trim() : null
}

/** The refusal of a package, as one plain sentence. */
export function packageRefusalMessage(error: unknown): string {
  const detail = detailOf(error)
  if (!Array.isArray(detail)) return themeErrorMessage(error)
  const messages = detail.map(messageOf).filter((msg): msg is string => msg !== null)
  return messages.length > 0 ? messages.join(MESSAGE_SEPARATOR) : PACKAGE_REQUEST_REFUSED
}
