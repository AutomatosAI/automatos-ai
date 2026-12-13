'use client'

/**
 * EXP-022 (IDEA-041 + IDEA-030) — Structured Decision Interview ("Grill-Me") card
 * rendered inside the shared inline A2UI chat-surface frame. Supports single-select,
 * multi-select, (Recommended) badge + rationale, inline Other free-text, and stepper
 * submission back into the conversation.
 */
import { useState } from 'react'
import { Check, CheckCircle2, ChevronLeft, ChevronRight, Sparkles } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { GrillAnswer, GrillQuestion } from '@/lib/dashboards/chat-artifact-helpers'
import { cn } from '@/lib/utils'

export interface GrillMeCardProps {
  readonly title: string
  readonly questions: readonly GrillQuestion[]
  readonly submittedAnswers?: readonly GrillAnswer[] | null
  readonly onSubmit: (answers: readonly GrillAnswer[]) => void
}

const OTHER_VALUE = '__other__'

export function GrillMeCard({ title, questions, submittedAnswers, onSubmit }: GrillMeCardProps) {
  const [step, setStep] = useState(0)
  const [selections, setSelections] = useState<Record<string, string[]>>(() => {
    const initial: Record<string, string[]> = {}
    for (const q of questions) {
      const rec = q.options.filter((o) => o.recommended).map((o) => o.label)
      if (rec.length > 0) initial[q.id] = q.isMultiSelect ? rec : [rec[0]]
    }
    return initial
  })
  const [others, setOthers] = useState<Record<string, string>>({})

  if (submittedAnswers && submittedAnswers.length > 0) {
    return (
      <div
        className="rounded-xl border border-border bg-card p-4 shadow-sm"
        data-testid="grill-me-locked"
      >
        <div className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          <CheckCircle2 className="h-4 w-4 text-emerald-500" />
          <span>Decisions locked · {title}</span>
        </div>
        <dl className="space-y-2.5 text-sm">
          {submittedAnswers.map((ans) => (
            <div key={ans.questionId} className="rounded-lg bg-muted/40 px-3 py-2">
              <dt className="text-xs text-muted-foreground">{ans.prompt}</dt>
              <dd className="mt-0.5 font-medium text-foreground">
                {[...ans.selected, ...(ans.otherText ? [`Other: ${ans.otherText}`] : [])].join(' · ')}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    )
  }

  const current = questions[step]
  if (!current) return null
  const picked = selections[current.id] ?? []
  const otherEnabled = picked.includes(OTHER_VALUE)
  const otherText = others[current.id] ?? ''

  const toggle = (value: string) => {
    setSelections((prev) => {
      const cur = prev[current.id] ?? []
      if (current.isMultiSelect) {
        const next = cur.includes(value) ? cur.filter((v) => v !== value) : [...cur, value]
        return { ...prev, [current.id]: next }
      }
      return { ...prev, [current.id]: [value] }
    })
  }

  const canAdvance =
    picked.length > 0 && (!otherEnabled || otherText.trim().length > 0)

  const handleFinish = () => {
    const answers: GrillAnswer[] = questions.map((q) => {
      const raw = selections[q.id] ?? []
      const named = raw.filter((v) => v !== OTHER_VALUE)
      const custom = raw.includes(OTHER_VALUE) ? (others[q.id] ?? '').trim() : undefined
      return {
        questionId: q.id,
        prompt: q.prompt,
        selected: named,
        ...(custom ? { otherText: custom } : {}),
      }
    })
    onSubmit(answers)
  }

  return (
    <div className="rounded-xl border border-border bg-card p-4 shadow-sm" data-testid="grill-me-card">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-primary" />
          <span className="font-mono text-[11px] uppercase tracking-wider text-muted-foreground">
            Decision interview · {title}
          </span>
        </div>
        <span className="rounded-full bg-muted px-2.5 py-0.5 font-mono text-[11px] text-muted-foreground">
          {step + 1} / {questions.length}
        </span>
      </div>

      <p className="mb-1 text-sm font-semibold text-foreground">{current.prompt}</p>
      {current.isMultiSelect && (
        <p className="mb-3 text-xs text-muted-foreground">Select all that apply</p>
      )}

      <div className="mt-3 space-y-2">
        {current.options.map((opt) => {
          const active = picked.includes(opt.label)
          return (
            <button
              key={opt.label}
              type="button"
              onClick={() => toggle(opt.label)}
              className={cn(
                'flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors',
                active
                  ? 'border-primary bg-primary/5 text-foreground'
                  : 'border-border bg-background hover:bg-muted/40',
              )}
            >
              <span
                className={cn(
                  'mt-0.5 flex h-4 w-4 flex-none items-center justify-center border text-[10px]',
                  current.isMultiSelect ? 'rounded' : 'rounded-full',
                  active ? 'border-primary bg-primary text-primary-foreground' : 'border-muted-foreground/40',
                )}
              >
                {active && <Check className="h-3 w-3" />}
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex flex-wrap items-center gap-2 text-sm font-medium">
                  <span>{opt.label}</span>
                  {opt.recommended && (
                    <span className="rounded-full bg-primary/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-primary">
                      Recommended
                    </span>
                  )}
                </span>
                {opt.rationale && (
                  <span className="mt-0.5 block text-xs text-muted-foreground">{opt.rationale}</span>
                )}
              </span>
            </button>
          )
        })}

        <div
          className={cn(
            'rounded-lg border px-3 py-2.5 transition-colors',
            otherEnabled ? 'border-primary bg-primary/5' : 'border-border bg-background',
          )}
        >
          <button
            type="button"
            onClick={() => toggle(OTHER_VALUE)}
            className="flex w-full items-center gap-3 text-left text-sm font-medium"
          >
            <span
              className={cn(
                'flex h-4 w-4 flex-none items-center justify-center border text-[10px]',
                current.isMultiSelect ? 'rounded' : 'rounded-full',
                otherEnabled ? 'border-primary bg-primary text-primary-foreground' : 'border-muted-foreground/40',
              )}
            >
              {otherEnabled && <Check className="h-3 w-3" />}
            </span>
            <span>Other (specify)</span>
          </button>
          {otherEnabled && (
            <Input
              value={otherText}
              onChange={(e) => setOthers((prev) => ({ ...prev, [current.id]: e.target.value }))}
              placeholder="Type your preferred approach..."
              className="mt-2 h-8 text-xs"
            />
          )}
        </div>
      </div>

      <div className="mt-4 flex items-center justify-between border-t border-border pt-3">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={step === 0}
          onClick={() => setStep((s) => Math.max(0, s - 1))}
        >
          <ChevronLeft className="mr-1 h-3.5 w-3.5" />
          Back
        </Button>
        {step < questions.length - 1 ? (
          <Button type="button" size="sm" disabled={!canAdvance} onClick={() => setStep((s) => s + 1)}>
            Next
            <ChevronRight className="ml-1 h-3.5 w-3.5" />
          </Button>
        ) : (
          <Button type="button" size="sm" disabled={!canAdvance} onClick={handleFinish}>
            Lock decisions
          </Button>
        )}
      </div>
    </div>
  )
}
