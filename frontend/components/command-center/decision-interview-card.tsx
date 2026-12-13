'use client'

/**
 * EXP-012 (IDEA-041) spike: inline Grill-Me Decision Interview Card.
 *
 * Strictly enforces #1045: NEVER renders when ``q.answered_by_approvers`` is true
 * (security approvals and approval-like questions remain neutral equal-weight chips).
 */

import { useState } from 'react'
import { Check } from 'lucide-react'
import { Button } from '@/components/ui/button'

export interface InterviewOption {
  label: string
  recommended?: boolean
  rationale?: string
}

export interface InterviewQuestion {
  id: string
  prompt: string
  options: InterviewOption[]
  multi_select?: boolean
  allow_other?: boolean
}

export interface DecisionInterviewSpec {
  mode: 'interview'
  questions: InterviewQuestion[]
}

export function extractDecisionInterview(details: unknown, answeredByApprovers?: boolean): DecisionInterviewSpec | null {
  if (answeredByApprovers) return null
  if (!details || typeof details !== 'object') return null
  const block = (details as Record<string, unknown>).interview as Record<string, unknown> | undefined
  if (!block || block.mode !== 'interview' || !Array.isArray(block.questions) || block.questions.length === 0) {
    return null
  }
  return block as unknown as DecisionInterviewSpec
}

export function DecisionInterviewCard({
  spec,
  busy,
  onSubmit,
}: {
  spec: DecisionInterviewSpec
  busy: boolean
  onSubmit: (formattedAnswer: string) => Promise<void> | void
}) {
  const [selected, setSelected] = useState<Record<string, string[]>>({})
  const [others, setOthers] = useState<Record<string, string>>({})

  const toggle = (q: InterviewQuestion, label: string) => {
    setSelected((prev) => {
      const current = prev[q.id] ?? []
      if (!q.multi_select) return { ...prev, [q.id]: [label] }
      return {
        ...prev,
        [q.id]: current.includes(label) ? current.filter((x) => x !== label) : [...current, label],
      }
    })
  }

  const allAnswered = spec.questions.every((q) => {
    const picks = selected[q.id] ?? []
    const other = (others[q.id] ?? '').trim()
    return picks.length > 0 || other.length > 0
  })

  const handleLock = () => {
    if (!allAnswered) return
    const lines = spec.questions.map((q) => {
      const picks = [...(selected[q.id] ?? [])]
      const other = (others[q.id] ?? '').trim()
      if (other) picks.push(`Other: ${other}`)
      return `- **${q.id}** (${q.prompt}): ${picks.join('; ')}`
    })
    void onSubmit(lines.join('\n'))
  }

  return (
    <div className="flex flex-col gap-3" aria-label="Decision interview">
      {spec.questions.map((q, idx) => {
        const picks = selected[q.id] ?? []
        return (
          <div key={q.id} className="flex flex-col gap-1.5 rounded border border-border/70 bg-muted/20 p-2.5">
            <p className="text-xs font-medium text-foreground">
              {idx + 1}. {q.prompt}
            </p>
            <div className="flex flex-col gap-1" role="group" aria-label={q.prompt}>
              {q.options.map((opt) => {
                const active = picks.includes(opt.label)
                return (
                  <button
                    key={opt.label}
                    type="button"
                    disabled={busy}
                    aria-pressed={active}
                    onClick={() => toggle(q, opt.label)}
                    className={`flex items-start justify-between gap-2 rounded border px-2.5 py-1.5 text-left text-xs transition ${
                      active ? 'border-primary bg-primary/10 text-foreground' : 'border-border bg-background hover:bg-muted/40'
                    }`}
                  >
                    <span className="flex flex-col">
                      <span className="font-medium">
                        {opt.label}
                        {opt.recommended && (
                          <span className="ml-1.5 rounded bg-primary/15 px-1.5 py-0.5 text-[10px] font-semibold text-primary">
                            Recommended
                          </span>
                        )}
                      </span>
                      {opt.rationale && <span className="text-[11px] text-muted-foreground">{opt.rationale}</span>}
                    </span>
                    {active && <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" />}
                  </button>
                )
              })}
            </div>
            {q.allow_other !== false && (
              <input
                type="text"
                disabled={busy}
                value={others[q.id] ?? ''}
                onChange={(e) => setOthers((prev) => ({ ...prev, [q.id]: e.target.value }))}
                placeholder="Other (specify)..."
                aria-label={`Other for ${q.id}`}
                className="rounded border border-border bg-background px-2 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-primary"
              />
            )}
          </div>
        )
      })}
      <Button size="sm" disabled={busy || !allAnswered} onClick={handleLock} className="self-start text-xs">
        Lock decisions
      </Button>
    </div>
  )
}
