'use client'

/**
 * The Code Canvas beside the chat (PRD-66): the workspace's files and a terminal, rooted at one folder. Opened by Code
 * in the message box's menu, by a link (/chat?repo=…, PRD-235 W2), or by picking a session agent, whose Claude Code
 * session it runs (PRD-239 S7 v2). While one is open the conversation is scoped to its folder.
 */
import { useCallback, useEffect, useRef } from 'react'
import { toast } from 'sonner'

import { WORKSPACE_ROOT, canvasTitleFor, normalizeCodeRoot } from '@/components/widgets/CodingCanvasWidget/code-root'
import type { CodingCanvasWidgetData, Widget } from '@/components/widgets/types'
import { apiClient } from '@/lib/api-client'
import { runtimeCanvasData, runtimeCanvasTitle, type RuntimeSession } from '@/lib/chat/runtime-canvas'
import type { NewWidget } from '@/lib/chat/tool-widgets'
import { useWorkspaceStore } from '@/stores/workspace-store'

const NO_WORKSPACE = 'No workspace selected'
const SESSION_FAILED = 'Could not open the session'

/** The folder, ticket and session a link opens the canvas on. */
export interface CodeCanvasLink {
  readonly root?: string
  readonly ticketId?: string
  /** Open the ticket's Claude Code session, covering the page. */
  readonly runtime?: boolean
}

export interface CodeCanvas {
  /** The folder of the open canvas, or null while none is open. */
  readonly root: string | null
  readonly open: (link?: CodeCanvasLink) => void
  /** Closes the code canvases and leaves everything else on the canvas alone. */
  readonly close: () => void
  /** Opens the session agent's Claude Code session for this conversation. */
  readonly openSession: (agentId: number) => Promise<void>
}

const isCodeCanvas = (widget: Widget): boolean => widget.type === 'coding_canvas'
const canvasData = (widget: Widget) => widget.data as CodingCanvasWidgetData
const rootOf = (widget: Widget): string => canvasData(widget).rootPath || WORKSPACE_ROOT

function codeCanvases(): Widget[] {
  return Object.values(useWorkspaceStore.getState().widgets).filter(isCodeCanvas)
}

/** Brings an open code canvas to the front. False when none matches. */
function broughtForward(matches: (widget: Widget) => boolean): boolean {
  const open = codeCanvases().find(matches)
  if (!open) return false
  useWorkspaceStore.getState().setActiveWidget(open.id)
  return true
}

function canvasWidget(title: string, data: CodingCanvasWidgetData, source: string): NewWidget<CodingCanvasWidgetData> {
  return {
    type: 'coding_canvas',
    title,
    data,
    metadata: { source: { type: 'user', name: source }, createdAt: new Date() },
    state: 'ready',
    createdAt: new Date().toISOString(),
  }
}

/** The active canvas's folder, else the first open one's, else null. */
function openRoot(widgets: Record<string, Widget>, activeId: string | null): string | null {
  const active = activeId ? widgets[activeId] : null
  const canvas = active && isCodeCanvas(active) ? active : Object.values(widgets).find(isCodeCanvas)
  return canvas ? rootOf(canvas) : null
}

/** Opens the canvas a link names, once, when the workspace is known. */
function useOpenedFromLink(link: CodeCanvasLink, workspaceId: string | undefined, open: CodeCanvas['open']): void {
  const opened = useRef(false)
  const { root, ticketId, runtime } = link
  useEffect(() => {
    if (!root || !workspaceId || opened.current) return
    opened.current = true
    open({ root, ticketId, runtime })
  }, [root, ticketId, runtime, workspaceId, open])
}

export function useCodeCanvas(workspaceId: string | undefined, chatId: string, link: CodeCanvasLink): CodeCanvas {
  const addWidget = useWorkspaceStore((s) => s.addWidget)
  const root = useWorkspaceStore((s) => openRoot(s.widgets, s.activeWidgetId))

  const open = useCallback(({ root: asked, ticketId, runtime = false }: CodeCanvasLink = {}) => {
    if (!workspaceId) {
      toast.error(NO_WORKSPACE)
      return
    }
    const folder = (asked && normalizeCodeRoot(asked)) || WORKSPACE_ROOT
    if (broughtForward((widget) => canvasData(widget).workspaceId === workspaceId && rootOf(widget) === folder)) return

    const session = runtime && ticketId
    const data: CodingCanvasWidgetData = {
      workspaceId,
      rootPath: folder,
      ...(ticketId ? { taskId: ticketId } : {}),
      ...(session ? { runtime: true, openFullscreen: true } : {}),
    }
    addWidget(canvasWidget(session ? `Session · ticket #${ticketId}` : canvasTitleFor(folder), data, 'code_canvas'))
  }, [workspaceId, addWidget])

  const openSession = useCallback(async (agentId: number) => {
    if (!workspaceId) {
      toast.error(NO_WORKSPACE)
      return
    }
    try {
      const session = await apiClient.request<RuntimeSession>('/api/v1/cli-hosts/sessions', {
        method: 'POST',
        body: JSON.stringify({ agent_id: agentId, chat_id: chatId }),
      })
      if (broughtForward((widget) => canvasData(widget).taskId === String(session.task_id))) return
      addWidget(canvasWidget(runtimeCanvasTitle(session), runtimeCanvasData(workspaceId, session), 'runtime_canvas'))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : SESSION_FAILED)
    }
  }, [workspaceId, chatId, addWidget])

  const close = useCallback(() => {
    useWorkspaceStore.getState().removeWidgets(codeCanvases().map((widget) => widget.id))
  }, [])

  useOpenedFromLink(link, workspaceId, open)
  return { root, open, close, openSession }
}
