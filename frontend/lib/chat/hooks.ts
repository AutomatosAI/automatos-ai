'use client'

import { useState, useCallback, useEffect, useRef } from 'react'
import { flushSync } from 'react-dom'
import { STREAM_RESUMED_EVENT } from '@/hooks/board-changes'
import { useAuth } from '@/lib/auth-hooks'
import type { ChatMessage, AppUsage, ToolCall, RoutingInfo } from '@/types'
import type { PageContext } from '@/lib/page-context'
// PRD-265: the paused code is credits-based. useChat keeps its local name until it is split under the code-shape limit.
import { CREDITS_EXHAUSTED_CODE as TRIAL_EXHAUSTED_CODE } from '@/lib/credits'
import { completeRunningToolCalls, upsertTaskCard, upsertToolCall } from '@/lib/chat/tool-calls'
import { useAwaitedReply } from '@/lib/chat/awaited-reply'
import { parseErrorFrame } from '@/lib/chat/errors'
import { withoutNarration } from '@/lib/chat/narration'
import { reportedSessionRefusal } from '@/lib/enterprise/chat-refusal'
import { generateUUID } from '@/lib/utils'
import { toast } from 'sonner'

/** PRD-238 S4: progress lines kept per message (the newest win). */
const PROGRESS_LINES_KEPT = 6

/** The API's own reason for refusing a send: the body's `detail`, or that detail's `message`. Null when it gives none. */
function refusalReason(body: string): string | null {
  try {
    const detail = (JSON.parse(body) as { detail?: unknown } | null)?.detail
    const reason = typeof detail === 'string' ? detail : (detail as { message?: unknown } | null | undefined)?.message
    return typeof reason === 'string' && reason.trim() ? reason.trim() : null
  } catch {
    return null // not JSON: the caller shows the body with its status
  }
}

export function useChat({
  id,
  initialMessages = [],
  selectedAgentId,
  missionMode = false,
  planMode = false,
  pageContext,
  onData,
  onChatIdUpdate,
  onRoutingDecision,
  initialAwaitingReply = false,
}: {
  id: string
  initialMessages?: ChatMessage[]
  selectedAgentId?: number | null
  missionMode?: boolean
  planMode?: boolean
  // PRD-221 S5 (extends PRD-220): structured page context — where the user is
  // plus what they're looking at (references only). Sent as request context,
  // injected prompt-side by the backend — never stored in the message or title.
  pageContext?: PageContext
  onData?: (data: any) => void
  onChatIdUpdate?: (chatId: string) => void
  onRoutingDecision?: (info: RoutingInfo) => void
  // PRD-237 S7: the server is still producing a reply for this chat (the page
  // reloaded mid-turn) — show the typing state until it merges in.
  initialAwaitingReply?: boolean
}) {
  const { getToken, isLoaded } = useAuth()
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages)
  const [usage, setUsage] = useState<AppUsage | undefined>()
  const [isLoading, setIsLoading] = useState(false)
  const [status, setStatus] = useState<'idle' | 'streaming' | 'error'>('idle')
  // PRD-222 US-014: a stable error code the surfaces can render deterministically.
  // Set to 'trial_exhausted' when a send is blocked by a spent trial (pre-stream
  // non-ok body or a mid-stream error line); reset at the start of every send.
  const [errorCode, setErrorCode] = useState<string | null>(null)
  const [chatId, setChatId] = useState(id)
  const abortControllerRef = useRef<AbortController | null>(null)

  // PRD-237 S7: a reload mid-reply. The turn finishes detached on the server; a
  // typing placeholder stands in until the reply is saved, Stop or a time limit.
  const { awaitingReply, awaitingRef, stopAwaiting, catchUp } = useAwaitedReply({
    chatId,
    initiallyAwaiting: initialAwaitingReply,
    setMessages,
  })

  // PRD-237 S7: leaving the surface (route change, tab switch) drops the
  // connection on purpose — the server finishes the turn detached and the
  // reply arrives via chat_changed. Stop is the only intentional cancel.
  useEffect(() => () => abortControllerRef.current?.abort(), [])

  // PRD-207: the id prop can move mid-mount (a live call binds the screen to
  // its thread) — follow it so the chat_changed merge listener and sends
  // target the conversation actually on screen.
  useEffect(() => {
    setChatId(id)
  }, [id])

  const stop = useCallback(() => {
    stopAwaiting()
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      setIsLoading(false)
      setStatus('idle')
    }
    // PRD-237 S7: the turn no longer dies with the connection, so Stop has to
    // say so — the cancel reaches whichever worker holds the turn.
    if (chatId) {
      void import('@/lib/chat/api')
        .then(({ cancelChatTurn }) => cancelChatTurn(chatId))
        .catch(() => {})
    }
  }, [chatId, stopAwaiting])

  // PRD-205 S7: a background producer posted into a chat (watcher verdict,
  // scheduled-task output). The SSE lane fans it out as a window event; when
  // it targets THIS conversation, bring in the messages the screen lacks. Events
  // sent while the lane was down are lost, so its return brings them in too.
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onChatChanged = (event: Event) => {
      const detail = (event as CustomEvent).detail as { chat_id?: string } | undefined
      if (!detail?.chat_id || !chatId || detail.chat_id !== chatId) return
      void catchUp()
    }
    const onStreamResumed = () => void catchUp()
    window.addEventListener('automatos:chat-changed', onChatChanged)
    window.addEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
    return () => {
      window.removeEventListener('automatos:chat-changed', onChatChanged)
      window.removeEventListener(STREAM_RESUMED_EVENT, onStreamResumed)
    }
  }, [chatId, catchUp])

  const sendMessage = useCallback(
    async (message: any) => {
      if (isLoading || awaitingRef.current) return

      const messageObj = typeof message === 'string'
        ? { role: 'user', content: message }
        : message

      const outgoingParts =
        Array.isArray(messageObj.parts) && messageObj.parts.length > 0
          ? messageObj.parts
          : [{ type: 'text', text: messageObj.content || '' }]

      const userMessage: ChatMessage = {
        id: generateUUID(),
        role: 'user',
        content: messageObj.content || '',
        parts: outgoingParts,
      }

      setMessages(prev => [...prev, userMessage])
      setIsLoading(true)
      setStatus('streaming')
      setErrorCode(null) // clear any prior block before this attempt

      // The reply has an id of its own until the turn says the one it is saved under.
      let replyId = generateUUID()
      const assistantMessage: ChatMessage = {
        id: replyId,
        role: 'assistant',
        content: '',
        parts: [],
      }

      setMessages(prev => [...prev, assistantMessage])

      // React runs an updater later, so each one keeps the id the reply had when it was made.
      const updateReply = (change: (reply: ChatMessage) => ChatMessage) => {
        const shownId = replyId
        setMessages((prev) => prev.map((m) => (m.id === shownId ? change(m) : m)))
      }
      const removeReply = () => {
        const shownId = replyId
        setMessages((prev) => prev.filter((m) => m.id !== shownId))
      }

      try {
        abortControllerRef.current = new AbortController()
        const token = isLoaded ? await getToken() : null
        
        // API key is handled server-side in /api/chat route to avoid exposing secrets in client bundle
        // Only use localStorage API key if explicitly set by user (non-sensitive identifier)
        const apiKey = typeof window !== 'undefined' 
          ? localStorage.getItem('api_key')
          : null
        
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(token ? { ...(token ? { Authorization: `Bearer ${token}` } : {}),} : {}),
            ...(apiKey ? { 'x-api-key': apiKey } : {}),
            // Ensure backend gets the correct workspace context (prevents dev fallback UUID)
            ...(typeof window !== 'undefined' && localStorage.getItem('last_active_workspace')
              ? { 'X-Workspace-ID': localStorage.getItem('last_active_workspace') as string }
              : {}),
          },
          body: JSON.stringify({
            id: chatId || '',
            message: {
              role: 'user',
              parts: outgoingParts,
            },
            // PRD: Unified Agent-Chat System — send agentId when one is selected.
            // PRD-180 S3 (F035): the no-agent branch no longer sends a client
            // model override (the backend never read it). With no agent, the
            // model resolves via the Auto tier server-side.
            ...(selectedAgentId ? { agentId: selectedAgentId } : {}),
            selectedVisibilityType: 'private',
            // PRD-82A: Mission mode — conversational mission planning
            ...(missionMode ? { missionMode: true } : {}),
            // Plan mode — research and strategy, no execution
            ...(planMode ? { planMode: true } : {}),
            // PRD-220: page context for the widget (prompt-only server-side)
            ...(pageContext ? { context: pageContext } : {}),
          }),
          signal: abortControllerRef.current.signal,
        })

        if (!response.ok) {
          let errorText = ''
          try {
            errorText = await response.text()
          } catch (e) {
            // ignore
          }
          // Remove the empty assistant placeholder to avoid "blank bot bubbles"
          removeReply()
          setIsLoading(false)
          setStatus('error')
          // PRD-222 US-014: a spent trial is blocked with a typed code — surface
          // it so the exhausted banner appears immediately (before the snapshot
          // refreshes). The gate can trip pre-stream (this non-ok body).
          if (errorText.includes(TRIAL_EXHAUSTED_CODE)) setErrorCode(TRIAL_EXHAUSTED_CODE)
          if (reportedSessionRefusal(response.status, errorText)) return // PRD-277 US-502: the dialog, not a toast
          toast.error(refusalReason(errorText) ?? `Chat request failed (${response.status})${errorText ? `: ${errorText}` : ''}`)
          return
        }

        // Extract routing decision from response headers (set by universal router)
        const routingAgentId = response.headers.get('x-routing-agent-id')
        const routingConfidence = response.headers.get('x-routing-confidence')
        const routingType = response.headers.get('x-routing-type')
        const routingReasoning = response.headers.get('x-routing-reasoning')
        const routingRequestId = response.headers.get('x-routing-request-id')

        let routingInfo: RoutingInfo | undefined
        if (routingAgentId && routingType) {
          routingInfo = {
            requestId: routingRequestId || undefined,
            agentId: parseInt(routingAgentId, 10),
            confidence: routingConfidence ? parseFloat(routingConfidence) : 0,
            routeType: routingType,
            reasoning: routingReasoning || '',
          }
          // Attach routing info to the assistant message immediately
          updateReply((m) => ({ ...m, routingInfo }))
          if (onRoutingDecision) onRoutingDecision(routingInfo)
        }

        const reader = response.body?.getReader()
        const decoder = new TextDecoder()
        let buffer = ''
        let accumulatedContent = ''

        while (reader) {
          const { done, value } = await reader.read()
          if (done) break

          buffer += decoder.decode(value, { stream: true })
          const lines = buffer.split('\n')
          buffer = lines.pop() || ''

          for (const line of lines) {
            if (!line.trim()) continue

            // AI SDK Data Stream format
            if (line.startsWith('0:')) {
              // Text chunk
              try {
                const text = JSON.parse(line.slice(2))
                accumulatedContent += text

                updateReply((m) => ({
                  ...m,
                  content: accumulatedContent,
                  parts: [{ type: 'text', text: accumulatedContent }],
                }))
              } catch (e) {
                // Skip parse errors
              }
            } else if (line.startsWith('d:')) {
              // Data event
              try {
                const data = JSON.parse(line.slice(2))

                // Handle chat-id event - critical for conversation continuity
                if (data.type === 'chat-id' && data.chatId) {
                  if (typeof data.messageId === 'string' && data.messageId) {
                    const savedId = data.messageId
                    // At once: the frames that follow file their cards under the id on screen.
                    flushSync(() => updateReply((m) => ({ ...m, id: savedId })))
                    replyId = savedId
                  }
                  setChatId(data.chatId)
                  if (onChatIdUpdate) onChatIdUpdate(data.chatId)
                } else if (data.type === 'tool-start' && data.data?.toolCallId) {
                  const now = new Date().toISOString()
                  const toolCall: ToolCall = {
                    toolCallId: data.data.toolCallId,
                    toolName: data.data.toolName || 'tool',
                    state: 'running',
                    input: data.data.input,
                    startedAt: now,
                  }

                  updateReply((m) => ({ ...m, toolCalls: upsertToolCall(m.toolCalls, toolCall) }))

                  if (onData) onData({ type: 'tool-start', data: data.data })
                } else if (data.type === 'tool-end' && data.data?.toolCallId) {
                  const now = new Date().toISOString()
                  const toolCall: ToolCall = {
                    toolCallId: data.data.toolCallId,
                    toolName: data.data.toolName || 'tool',
                    // PRD-238 S3: a skipped (de-duplicated) call closes its line
                    // as done-without-running, never as an error.
                    state: data.data.success || data.data.skipped ? 'completed' : 'error',
                    error: data.data.error,
                    durationMs: data.data.durationMs,
                    summary: data.data.summary,
                    skipped: Boolean(data.data.skipped),
                    endedAt: now,
                  }

                  updateReply((m) => ({ ...m, toolCalls: upsertToolCall(m.toolCalls, toolCall) }))

                  if (onData) onData({ type: 'tool-end', data: data.data })
                } else if (data.type === 'tool-data' && data.data) {
                  updateReply((m) => ({
                    ...m,
                    database_results: data.data.database_results || m.database_results,
                    documents: data.data.documents || m.documents,
                    // Convert snake_case from backend to camelCase for frontend
                    codeSnippets: data.data.code_snippets || m.codeSnippets,
                    // PRD-238 S6: a ticket card (filed / checked / awaited), one per ticket id
                    taskCards: data.data.task_card
                      ? upsertTaskCard(m.taskCards, data.data.task_card)
                      : m.taskCards,
                  }))
                  if (onData) onData({ type: 'tool-data', data: data.data })
                } else if (data.type === 'usage' && data.data) {
                  setUsage({
                    promptTokens: data.data.promptTokens || 0,
                    completionTokens: data.data.completionTokens || 0,
                    totalTokens: data.data.totalTokens || 0,
                  })
                  if (onData) onData({ type: 'data-usage', data: data.data })
                }
                // PRD-67: Forward agent-info (including CTO mode) to onData
                else if (data.type === 'agent-info' && data.agent) {
                  if (onData) onData({ type: 'agent-info', data: data.agent })
                }
                // US-015: Widget SSE events — forward to onData for workspace store
                else if (data.type === 'memory-injected' && data.data) {
                  if (onData) onData({ type: 'memory-injected', data: data.data })
                } else if (data.type === 'memory-stored' && data.data) {
                  if (onData) onData({ type: 'memory-stored', data: data.data })
                } else if (data.type === 'workflow-update' && data.data) {
                  if (onData) onData({ type: 'workflow-update', data: data.data })
                }
                // PRD-125 Phase 1: Forward mission-suggestion to onData for chat card
                else if (data.type === 'mission-suggestion' && data.data) {
                  if (onData) onData({ type: 'mission-suggestion', data: data.data })
                }
                // PRD-238 S1: the thinking channel — shown live, never as the answer.
                else if (data.type === 'reasoning' && typeof data.data?.delta === 'string') {
                  const delta = data.data.delta as string
                  updateReply((m) => ({ ...m, reasoning: (m.reasoning ?? '') + delta }))
                }
                // F186: the text just streamed was narration (the round called tools) or,
                // retracted, a claim F108 nudged. It leaves the answer; narration joins the trail.
                else if (data.type === 'narration' && typeof data.data?.text === 'string') {
                  const said = data.data.text as string
                  const retracted = data.data.retracted === true
                  accumulatedContent = withoutNarration(accumulatedContent, said)
                  updateReply((m) => ({
                    ...m,
                    content: accumulatedContent,
                    parts: [{ type: 'text', text: accumulatedContent }],
                    ...(retracted
                      ? {}
                      : { progress: [...(m.progress ?? []).slice(-(PROGRESS_LINES_KEPT - 1)), said] }),
                  }))
                }
                // PRD-238 S4: a progress line from inside a long-running tool call.
                else if (data.type === 'progress' && typeof data.data?.text === 'string') {
                  const line = data.data.text as string
                  updateReply((m) => ({
                    ...m,
                    progress: [...(m.progress ?? []).slice(-(PROGRESS_LINES_KEPT - 1)), line],
                  }))
                }
                // PRD-238 S3: the turn is over — nothing may keep spinning.
                else if (data.type === 'finish') {
                  const endedAt = new Date().toISOString()
                  updateReply((m) => ({ ...m, toolCalls: completeRunningToolCalls(m.toolCalls, endedAt) }))
                }
                // F091-C2: a "no" in chat — offer to withdraw the request still pending.
                else if (data.type === 'withdraw_offer' && Array.isArray(data.data?.requests)) {
                  const offer = {
                    message: String(data.data.message ?? ''),
                    requests: data.data.requests as Array<{ grant_id: number; action?: string | null; reason?: string | null }>,
                  }
                  updateReply((m) => ({ ...m, withdrawOffer: offer }))
                }
                // PRD-238 S3: a cap ended the turn — say so instead of going quiet.
                else if (data.type === 'limit_reached' && data.data?.message) {
                  const limit = {
                    limit: String(data.data.limit ?? ''),
                    value: Number(data.data.value ?? 0),
                    message: String(data.data.message),
                  }
                  updateReply((m) => ({ ...m, limitReached: limit }))
                }
              } catch (e) {
                // Skip parse errors
              }
            } else if (line.startsWith('e:')) {
              // PRD-239 S4: a failed turn is shown in the reply bubble and toasted —
              // never only logged. The placeholder stays so the sentence has a home.
              const errLine = line.slice(2)
              const turnError = parseErrorFrame(errLine)
              console.error('[Chat] Error:', errLine)
              setStatus('error')
              updateReply((m) => ({ ...m, error: turnError }))
              toast.error(turnError.message)
              // PRD-222 US-014: mid-stream trial block → typed code for the banner.
              if (turnError.code === TRIAL_EXHAUSTED_CODE || errLine.includes(TRIAL_EXHAUSTED_CODE)) {
                setErrorCode(TRIAL_EXHAUSTED_CODE)
              }
            }
          }
        }

        setIsLoading(false)
        setStatus('idle')
      } catch (error: any) {
        if (error.name !== 'AbortError') {
          console.error('[Chat] Error:', error)
          setStatus('error')
          toast.error(error?.message || 'Chat failed')
        }
        // Remove the empty assistant placeholder to avoid "blank bot bubbles"
        removeReply()
        setIsLoading(false)
      }
    },
    [chatId, isLoading, awaitingRef, selectedAgentId, missionMode, planMode, pageContext, onData, onChatIdUpdate, onRoutingDecision]
  )

  return {
    messages,
    setMessages,
    sendMessage,
    // PRD-237 S7: an awaited detached reply reads as streaming to the surfaces.
    status: awaitingReply ? 'streaming' : status,
    stop,
    isLoading: isLoading || awaitingReply,
    awaitingReply,
    usage,
    // PRD-222 US-014: 'trial_exhausted' when the last send was blocked by a
    // spent trial; null otherwise. Drives the deterministic exhausted banner.
    errorCode,
  }
}
