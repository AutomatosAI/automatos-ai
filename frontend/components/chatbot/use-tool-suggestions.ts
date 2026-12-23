'use client'

/**
 * PRD-40/41 — the suggestions for one of the picked agent's apps: `ask` loads them (asking again for the same app puts
 * them away), and `bar` is what ToolSuggestionBar draws above the message box. A suggestion chosen is sent as the
 * person's message.
 */
import { useCallback, useState } from 'react'
import { toast } from 'sonner'

import type { ToolSuggestionBarProps } from '@/components/suggestions/ToolSuggestionBar'
import type { SuggestionResponse } from '@/components/suggestions/types'
import { analytics } from '@/lib/analytics'
import { apiClient } from '@/lib/api-client'

const LOCATION = 'chat'

interface Shown {
  readonly app: string | null
  readonly suggestions: string[]
  readonly hasContext: boolean
  readonly isLoading: boolean
}

const NOTHING_SHOWN: Shown = { app: null, suggestions: [], hasContext: false, isLoading: false }

export interface ToolSuggestions {
  readonly ask: (appName: string) => void
  readonly bar: ToolSuggestionBarProps
}

export interface ToolSuggestionsOptions {
  readonly chatId: string
  /** The person, when known: the suggestions then draw on what they did lately. */
  readonly userId?: string
  readonly onSend: (text: string) => void
}

function suggestionsUrl(appName: string, userId: string | undefined, chatId: string): string {
  const url = `/api/tools/${appName}/suggestions`
  if (!userId || !chatId) return url
  return `${url}?${new URLSearchParams({ user_id: userId, session_id: chatId }).toString()}`
}

export function useToolSuggestions({ chatId, userId, onSend }: ToolSuggestionsOptions): ToolSuggestions {
  const [shown, setShown] = useState<Shown>(NOTHING_SHOWN)
  const { app } = shown
  const onClose = useCallback(() => setShown(NOTHING_SHOWN), [])

  const load = useCallback(async (appName: string) => {
    setShown((prev) => ({ ...prev, app: appName, isLoading: true }))
    try {
      const data = await apiClient.request<SuggestionResponse>(suggestionsUrl(appName, userId, chatId))
      const suggestions = data.suggestions || []
      const hasContext = data.has_context || false
      setShown({ app: appName, suggestions, hasContext, isLoading: false })
      analytics.track('suggestions_loaded', {
        app: appName, source: data.source, count: suggestions.length, has_context: hasContext,
      })
    } catch (error) {
      console.error('Failed to fetch tool suggestions:', error)
      toast.error(`Failed to load suggestions for ${appName}`)
      setShown(NOTHING_SHOWN)
    }
  }, [userId, chatId])

  const ask = useCallback((appName: string) => {
    analytics.track('tool_icon_clicked', { app: appName, location: LOCATION })
    if (app === appName) onClose()
    else void load(appName)
  }, [app, load, onClose])

  const onSuggestionClick = useCallback((suggestion: string) => {
    analytics.track('suggestion_clicked', { app: app || 'unknown', suggestion, location: LOCATION })
    onSend(suggestion)
    onClose()
  }, [app, onSend, onClose])

  return {
    ask,
    bar: {
      suggestions: shown.suggestions,
      activeTool: app,
      hasContext: shown.hasContext,
      isLoading: shown.isLoading,
      onSuggestionClick,
      onClose,
    },
  }
}
