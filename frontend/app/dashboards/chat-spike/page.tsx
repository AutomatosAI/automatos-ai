'use client'

/**
 * EXP-022 (IDEA-030 + IDEA-041) — Interactive A2UI-in-Chat live browser spike at
 * `/dashboards/chat-spike`. Demonstrates:
 *   1. Auto rendering live A2UI 1.0 charts/stats/tables directly inside chat turns
 *      using real local workspace data (`POST /api/dashboards/draft`).
 *   2. Iterative chat refinements ("switch to pie chart", "bar chart") + inline chart switcher.
 *   3. One-click "Add to a dashboard" (create new OR append to any existing dashboard).
 *   4. Interactive "Grill-Me" Decision Interview card (`IDEA-041`) rendered inside the
 *      exact same chat-surface host, locking decisions and generating a matching KPI artifact.
 */
import { useState } from 'react'
import { Send, Sparkles } from 'lucide-react'

import { ChatA2uiCard } from '@/components/dashboards/chat-artifact/chat-a2ui-card'
import { GrillMeCard } from '@/components/dashboards/chat-artifact/grill-me-card'
import { DashboardsGate } from '@/components/dashboards/page/dashboards-gate'
import { MainLayout } from '@/components/layout/main-layout'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  buildSpendArtifact,
  buildWeeklyPerformanceArtifact,
  SAAS_LAUNCH_GRILL_QUESTIONS,
  switchChartKind,
  type ChartKind,
  type ChatArtifactSpec,
  type GrillAnswer,
  type GrillQuestion,
} from '@/lib/dashboards/chat-artifact-helpers'

export const dynamic = 'force-dynamic'

interface SpikeMessage {
  readonly id: string
  readonly role: 'user' | 'assistant'
  readonly text: string
  readonly artifact?: ChatArtifactSpec
  readonly interview?: {
    readonly title: string
    readonly questions: readonly GrillQuestion[]
    readonly submitted?: readonly GrillAnswer[]
  }
}

const STARTER_PROMPTS = [
  'Show me our 30-day LLM spend as an area chart',
  'Show me weekly agent performance as a bar chart',
  'Switch the chart to a pie chart',
  'Grill me on the Q1 SaaS launch decisions',
]

function detectKind(text: string): ChartKind | null {
  const lower = text.toLowerCase()
  if (lower.includes('pie') || lower.includes('donut') || lower.includes('parts')) return 'parts'
  if (lower.includes('line')) return 'line'
  if (lower.includes('area')) return 'area'
  if (lower.includes('bar')) return 'bar'
  return null
}

function ChatSpikeWorkbench() {
  const [messages, setMessages] = useState<SpikeMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: 'Ask me for a live chart, weekly performance, or a Grill-Me decision interview. Every A2UI artifact below runs real workspace feeds via POST /api/dashboards/draft and can be promoted straight into Dashboards.',
    },
  ])
  const [input, setInput] = useState('')

  const sendPrompt = (rawText: string) => {
    const text = rawText.trim()
    if (!text) return
    const userMsg: SpikeMessage = { id: `u_${Date.now()}`, role: 'user', text }
    const lower = text.toLowerCase()
    const kind = detectKind(text)

    let reply: SpikeMessage
    if (lower.includes('grill') || lower.includes('interview') || lower.includes('decide')) {
      reply = {
        id: `a_${Date.now() + 1}`,
        role: 'assistant',
        text: 'Let’s lock the 3 open Q1 launch calls quickly — I pre-highlighted the recommended defaults:',
        interview: {
          title: 'Q1 SaaS Launch Decisions',
          questions: SAAS_LAUNCH_GRILL_QUESTIONS,
        },
      }
    } else if (lower.includes('spend') || lower.includes('cost') || lower.includes('llm')) {
      const artifact = buildSpendArtifact(kind ?? 'area')
      reply = {
        id: `a_${Date.now() + 1}`,
        role: 'assistant',
        text: 'Here is your live 30-day LLM spend and top agents breakdown. Would you like me to add this to a dashboard?',
        artifact,
      }
    } else if (lower.includes('performance') || lower.includes('weekly') || lower.includes('deliverable')) {
      const artifact = buildWeeklyPerformanceArtifact(kind ?? 'bar')
      reply = {
        id: `a_${Date.now() + 1}`,
        role: 'assistant',
        text: 'Here is your 7-day agent performance and latest deliverables. Want me to add this to a dashboard?',
        artifact,
      }
    } else if (kind !== null) {
      const lastWithArtifact = [...messages].reverse().find((m) => m.artifact)
      const base = lastWithArtifact?.artifact ?? buildWeeklyPerformanceArtifact('bar')
      const updated: ChatArtifactSpec = {
        ...base,
        document: switchChartKind(base.document, kind),
      }
      reply = {
        id: `a_${Date.now() + 1}`,
        role: 'assistant',
        text: `Switched "${base.title}" to a ${kind === 'parts' ? 'pie' : kind} chart. Would you like me to add it to a dashboard?`,
        artifact: updated,
      }
    } else {
      const artifact = buildWeeklyPerformanceArtifact('bar')
      reply = {
        id: `a_${Date.now() + 1}`,
        role: 'assistant',
        text: 'Here is a live workspace snapshot built with A2UI 1.0. Try asking for "30-day LLM spend", "switch to pie chart", or "grill me on launch decisions" — or click Add to a dashboard.',
        artifact,
      }
    }

    setMessages((prev) => [...prev, userMsg, reply])
    setInput('')
  }

  const handleInterviewSubmit = (messageId: string, answers: readonly GrillAnswer[]) => {
    setMessages((prev) => [
      ...prev.map((m) =>
        m.id === messageId && m.interview
          ? { ...m, interview: { ...m.interview, submitted: answers } }
          : m,
      ),
      {
        id: `a_locked_${Date.now()}`,
        role: 'assistant',
        text: `Locked ${answers.length} launch decisions. Here is your live 30-day spend telemetry to track against them — click "Add to a dashboard" to keep it pinned:`,
        artifact: buildSpendArtifact('bar'),
      },
    ])
  }

  return (
    <div className="mx-auto flex h-[calc(100vh-4rem)] max-w-4xl flex-col px-6 py-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-primary" />
            <h1 className="font-serif text-xl font-semibold text-foreground">
              A2UI in Chat + Grill-Me Spike (EXP-022)
            </h1>
          </div>
          <p className="text-xs text-muted-foreground">
            Live PRD-300 A2UI 1.0 artifacts & IDEA-041 decision interviews inside chat — wired to real workspace feeds & Dashboards API.
          </p>
        </div>
      </div>

      <div className="mb-3 flex flex-wrap gap-2">
        {STARTER_PROMPTS.map((prompt) => (
          <Button
            key={prompt}
            type="button"
            variant="outline"
            size="sm"
            className="h-7 rounded-full text-xs"
            onClick={() => sendPrompt(prompt)}
          >
            {prompt}
          </Button>
        ))}
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto pr-1">
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={msg.role === 'user' ? 'flex justify-end' : 'space-y-3'}
          >
            <div
              className={
                msg.role === 'user'
                  ? 'max-w-[80%] rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground'
                  : 'max-w-[92%] rounded-2xl border border-border bg-muted/30 px-4 py-2.5 text-sm text-foreground'
              }
            >
              {msg.text}
            </div>

            {msg.artifact && (
              <div className="max-w-full">
                <ChatA2uiCard
                  title={msg.artifact.title}
                  describedAs={msg.artifact.describedAs}
                  document={msg.artifact.document}
                />
              </div>
            )}

            {msg.interview && (
              <div className="max-w-2xl">
                <GrillMeCard
                  title={msg.interview.title}
                  questions={msg.interview.questions}
                  submittedAnswers={msg.interview.submitted}
                  onSubmit={(answers) => handleInterviewSubmit(msg.id, answers)}
                />
              </div>
            )}
          </div>
        ))}
      </div>

      <form
        className="mt-4 flex items-center gap-2 border-t border-border pt-3"
        onSubmit={(e) => {
          e.preventDefault()
          sendPrompt(input)
        }}
      >
        <Input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder='Try "Show 30-day LLM spend as a pie chart" or "Grill me on launch decisions"...'
          className="flex-1"
        />
        <Button type="submit" size="sm" className="gap-1.5">
          <Send className="h-3.5 w-3.5" />
          Send
        </Button>
      </form>
    </div>
  )
}

export default function ChatSpikePage() {
  return (
    <MainLayout>
      <DashboardsGate>
        <ChatSpikeWorkbench />
      </DashboardsGate>
    </MainLayout>
  )
}
