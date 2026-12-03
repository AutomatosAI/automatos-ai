/**
 * PRD-291 §4.4 — which shape the Model tab has, from two facts: the runtime on the page's settings form and
 * whether the server says session mode is on (D19). No edition is named here: the edition reaches the tab
 * only through the server's answer. Pure.
 */
import type { RuntimeFields, RuntimeKind } from '@/components/agents/runtime-section'

/** The page's `setRuntimeField`. */
export type SetRuntimeField = <K extends keyof RuntimeFields>(key: K, value: RuntimeFields[K]) => void

/**
 * - `api`: the closed model field and the five settings.
 * - `session`: the session line, CLI, Model (optional), the workspace folder group and the session tools.
 * - `session-off`: a session agent where session mode is off: the line, why, and the move to an API model.
 * - `session-unknown`: a session agent while session mode is not yet known: the line only, so neither the
 *   session fields nor the "off" sentence flash, and no session read is made.
 */
export type ModelTabShape = 'api' | 'session' | 'session-off' | 'session-unknown'

export function modelTabShape(runtime: RuntimeKind, sessionModeOn: boolean | null): ModelTabShape {
  if (runtime !== 'cli') return 'api'
  if (sessionModeOn === true) return 'session'
  return sessionModeOn === false ? 'session-off' : 'session-unknown'
}

/** The Runtime choice is drawn only while the server says session mode is on (D19). */
export function showsRuntimeChoice(sessionModeOn: boolean | null): boolean {
  return sessionModeOn === true
}
