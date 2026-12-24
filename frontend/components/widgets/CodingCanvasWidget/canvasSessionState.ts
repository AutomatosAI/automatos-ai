/**
 * Canvas session UI state reducer
 * PRD-170 S3
 *
 * Pure fold of the validated canvas event stream (see `canvasEvents.ts`) into
 * the state the session panel renders: ordered turns beside the file tree, a
 * live session status, the files the session has written (with a
 * monotonically-increasing `treeRefreshTick`) that the tree and the editor
 * follow, and the pending permission requests S4 turns into approval cards.
 *
 * Kept pure (no React, no I/O) so it is exhaustively unit-testable; the panel
 * feeds it events from the SSE stream and renders the result.
 */

import {
  CanvasEventType,
  assistantText,
  toolCallData,
  type CanvasEventEnvelope,
} from './canvasEvents'

export type CanvasSessionStatus =
  | 'idle'
  | 'starting'
  | 'running'
  | 'stopped'
  | 'failed'

export interface CanvasTurnItem {
  kind: 'text' | 'tool_call' | 'file_edit' | 'user'
  text?: string
  toolName?: string
  path?: string | null
}

export interface CanvasPermissionRequest {
  requestId: string | null
  toolName: string
  path: string | null
}

/** A file edit the session has announced: it may still be waiting for approval, or be refused. */
interface AnnouncedEdit {
  toolId: string
  path: string | null
}

export interface CanvasSessionUiState {
  status: CanvasSessionStatus
  error: string | null
  turns: CanvasTurnItem[]
  pendingPermissions: CanvasPermissionRequest[]
  announcedEdits: AnnouncedEdit[]
  /** Every file the session has written, in order. It only grows, so a reader can tell what is new. */
  writtenFiles: string[]
  /** Bumped for every written file; the panel reads the changes again when it moves. */
  treeRefreshTick: number
  /** Count of completed turns (result markers) — for "N turns" UI. */
  completedTurns: number
}

export const initialCanvasSessionState: CanvasSessionUiState = {
  status: 'idle',
  error: null,
  turns: [],
  pendingPermissions: [],
  announcedEdits: [],
  writtenFiles: [],
  treeRefreshTick: 0,
  completedTurns: 0,
}

function statusFromEvent(raw: unknown): CanvasSessionStatus | null {
  switch (raw) {
    case 'starting':
      return 'starting'
    case 'running':
      return 'running'
    case 'stopped':
      return 'stopped'
    case 'failed':
      return 'failed'
    default:
      return null
  }
}

function withStatus(state: CanvasSessionUiState, ev: CanvasEventEnvelope): CanvasSessionUiState {
  const next = statusFromEvent(ev.data.status)
  if (next === null) return state
  const failure = typeof ev.data.error === 'string' ? ev.data.error : state.error
  const updated = { ...state, status: next, error: next === 'failed' ? failure : null }
  return next === 'stopped' || next === 'failed' ? withAnnouncedWritten(updated) : updated
}

function withWritten(state: CanvasSessionUiState, edits: { path: string | null }[]): CanvasSessionUiState {
  const paths = edits.flatMap(({ path }) => (path ? [path] : []))
  return {
    ...state,
    writtenFiles: [...state.writtenFiles, ...paths],
    treeRefreshTick: state.treeRefreshTick + edits.length,
  }
}

/** Nothing runs any more: an edit whose result never came has been written, if it ever will be. */
function withAnnouncedWritten(state: CanvasSessionUiState): CanvasSessionUiState {
  if (state.announcedEdits.length === 0) return state
  return withWritten({ ...state, announcedEdits: [] }, state.announcedEdits)
}

function withFileEdit(state: CanvasSessionUiState, ev: CanvasEventEnvelope): CanvasSessionUiState {
  const { toolName, toolId, path } = toolCallData(ev)
  const shown: CanvasSessionUiState = {
    ...state,
    turns: [...state.turns, { kind: 'file_edit', toolName, path }],
  }
  // With a tool id the edit is announced before it runs, and its result follows under that id.
  // Without one (a ticket's session) it is reported once the file is written.
  return toolId === null
    ? withWritten(shown, [{ path }])
    : { ...shown, announcedEdits: [...state.announcedEdits, { toolId, path }] }
}

function withToolResult(state: CanvasSessionUiState, ev: CanvasEventEnvelope): CanvasSessionUiState {
  const { toolId } = toolCallData(ev)
  const edit = state.announcedEdits.find((e) => e.toolId === toolId)
  if (!edit) return state
  const settled = { ...state, announcedEdits: state.announcedEdits.filter((e) => e !== edit) }
  return ev.data.is_error === true ? settled : withWritten(settled, [edit])
}

/**
 * Fold one validated canvas event into the session UI state. Always returns a
 * NEW state object (immutable) so React re-renders cleanly.
 */
export function reduceCanvasEvent(
  state: CanvasSessionUiState,
  ev: CanvasEventEnvelope
): CanvasSessionUiState {
  switch (ev.event_type) {
    case CanvasEventType.SessionStatus:
      return withStatus(state, ev)

    case CanvasEventType.AssistantText: {
      const text = assistantText(ev)
      if (!text) return state
      return { ...state, turns: [...state.turns, { kind: 'text', text }] }
    }

    case CanvasEventType.ToolCall: {
      const { toolName, path } = toolCallData(ev)
      return {
        ...state,
        turns: [...state.turns, { kind: 'tool_call', toolName, path }],
      }
    }

    case CanvasEventType.FileEdit:
      return withFileEdit(state, ev)

    case CanvasEventType.ToolResult:
      return withToolResult(state, ev)

    case CanvasEventType.PermissionRequest: {
      const req: CanvasPermissionRequest = {
        requestId:
          typeof ev.data.request_id === 'string' ? ev.data.request_id : null,
        toolName:
          typeof ev.data.tool_name === 'string' ? ev.data.tool_name : '',
        path: typeof ev.data.path === 'string' ? ev.data.path : null,
      }
      return {
        ...state,
        pendingPermissions: [...state.pendingPermissions, req],
      }
    }

    case CanvasEventType.TurnComplete:
      return withAnnouncedWritten({ ...state, completedTurns: state.completedTurns + 1 })

    default:
      return state
  }
}

/**
 * Optimistically append the user's prompt as a turn (PRD-203 C·S7) so the
 * composer echoes it immediately; the agent's streamed reply follows via the
 * SSE event fold. Pure + immutable — empty/whitespace prompts are a no-op.
 */
export function appendUserPrompt(
  state: CanvasSessionUiState,
  text: string
): CanvasSessionUiState {
  const trimmed = text.trim()
  if (!trimmed) return state
  return { ...state, turns: [...state.turns, { kind: 'user', text: trimmed }] }
}

/** Take back the latest echo of a prompt that never reached the session. */
export function removeUserPrompt(
  state: CanvasSessionUiState,
  text: string
): CanvasSessionUiState {
  const index = state.turns.map((t) => t.kind === 'user' && t.text === text.trim()).lastIndexOf(true)
  if (index < 0) return state
  return { ...state, turns: state.turns.filter((_, i) => i !== index) }
}

/** Resolve (drop) a pending permission request once approved/denied (S4). */
export function resolvePermission(
  state: CanvasSessionUiState,
  requestId: string | null
): CanvasSessionUiState {
  return {
    ...state,
    pendingPermissions: state.pendingPermissions.filter(
      (p) => p.requestId !== requestId
    ),
  }
}
