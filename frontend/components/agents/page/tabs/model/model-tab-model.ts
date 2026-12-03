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

/**
 * PRD-291 §4.9a — what the tab's side column holds for a shape. The main column holds where the agent runs,
 * the model and the profile; the side holds what is set once:
 * - `sliders`: an API agent's five settings (Temperature, Max output tokens, the three Advanced values).
 * - `session-tools`: a session agent's tools, a list ticked once with the lines to read beside it.
 * - null: the two notices (`session-off`, `session-unknown`) have nothing for a side, and none is drawn.
 */
export type ModelTabSide = 'sliders' | 'session-tools'

export function modelTabSide(shape: ModelTabShape): ModelTabSide | null {
  if (shape === 'api') return 'sliders'
  return shape === 'session' ? 'session-tools' : null
}
