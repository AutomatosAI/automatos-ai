'use client'

/**
 * What a reply's sources open on the canvas (PRD-38.1): a code snippet, a document, a database result. The widgets are
 * built where a live turn's are (lib/chat/tool-widgets.ts); a snippet or a document already open is brought forward
 * instead of opened twice, and a document that came with an excerpt only fetches the rest of itself.
 */
import { useCallback } from 'react'
import { toast } from 'sonner'

import type { CodeWidgetData, DocumentWidgetData, Widget } from '@/components/widgets/types'
import { apiClient } from '@/lib/api-client'
import { codeWidget, databaseWidget, documentWidget, type NewWidget } from '@/lib/chat/tool-widgets'
import { useWorkspaceStore } from '@/stores/workspace-store'
import type { CodeSnippet, DatabaseResult, DocumentReference } from '@/types'

interface DocumentContent {
  chunks?: Array<{ content?: string } | null>
  chunk_count?: number
}

export interface CanvasOpeners {
  readonly openCode: (snippet: CodeSnippet) => void
  readonly openDocument: (doc: DocumentReference) => void
  readonly openDatabaseResult: (result: DatabaseResult) => void
}

/** Brings the widget `matches` picks to the front. False when none is open. */
function broughtForward(matches: (widget: Widget) => boolean): boolean {
  const { widgets, setActiveWidget } = useWorkspaceStore.getState()
  const open = Object.values(widgets).find(matches)
  if (!open) return false
  setActiveWidget(open.id)
  return true
}

/** Puts the whole document into a widget that opened with an excerpt. */
async function loadWholeDocument(doc: DocumentReference, widgetId: string, opened: DocumentWidgetData): Promise<void> {
  const { updateWidget } = useWorkspaceStore.getState()
  try {
    const whole = await apiClient.request<DocumentContent>(`/api/documents/${doc.id}/content`)
    const text = Array.isArray(whole?.chunks)
      ? whole.chunks.map((chunk) => chunk?.content ?? '').filter(Boolean).join('\n\n')
      : opened.content
    updateWidget(widgetId, {
      data: {
        ...opened,
        content: text || opened.content,
        chunkCount: whole?.chunk_count ?? doc.chunk_count,
        hasFullContent: true,
      },
      state: 'ready',
    })
  } catch (error) {
    console.error('Failed to load document content', error)
    toast.error('Failed to load full document content')
    updateWidget(widgetId, { state: 'error', error: { message: 'Failed to load full document' } })
  }
}

/** The openers a reply's sources call, for the conversation `chatId`. */
export function useCanvasOpeners(chatId: string): CanvasOpeners {
  const addWidget = useWorkspaceStore((s) => s.addWidget)

  const openCode = useCallback((snippet: CodeSnippet) => {
    const sameSnippet = (widget: Widget) => {
      const data = widget.data as Partial<CodeWidgetData> | undefined
      return widget.type === 'code' && data?.filePath === snippet.file_path && data?.symbolName === snippet.symbol_name
    }
    if (!broughtForward(sameSnippet)) addWidget(codeWidget(snippet, chatId))
  }, [chatId, addWidget])

  const openDocument = useCallback((doc: DocumentReference) => {
    const filename = doc.filename || doc.title || 'Document'
    const sameDocument = (widget: Widget) =>
      widget.type === 'document' && (widget.data as Partial<DocumentWidgetData> | undefined)?.filename === filename
    if (broughtForward(sameDocument)) return

    const widget: NewWidget<DocumentWidgetData> = {
      ...documentWidget({ ...doc, filename }, chatId),
      state: doc.has_full_content ? 'ready' : 'loading',
    }
    const widgetId = addWidget(widget)
    if (doc.id && !doc.has_full_content) void loadWholeDocument(doc, widgetId, widget.data)
  }, [chatId, addWidget])

  const openDatabaseResult = useCallback((result: DatabaseResult) => {
    addWidget(databaseWidget(result, chatId))
  }, [chatId, addWidget])

  return { openCode, openDocument, openDatabaseResult }
}
