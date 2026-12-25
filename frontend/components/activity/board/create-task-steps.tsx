'use client'

import { motion } from 'framer-motion'
import { Sparkles, Loader2, ArrowLeft, Check } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { PremiumIcon } from '@/components/shared/premium-icon'
import type { PlanResponse, RefineResponse } from '@/hooks/use-board-tasks-api'
import type { TaskPriority, ReviewMode } from '@/types/board'
import { cantRunLine } from '@/lib/agent-constants'
import { cn } from '@/lib/utils'
import { SCHEDULE_MODE_OPTIONS, type ScheduleMode } from './schedule-choice'

// ============= QUICK CREATE =============

export interface QuickCreateFormProps {
  title: string
  description: string
  priority: TaskPriority
  agentId: string
  tags: string
  reviewMode: ReviewMode
  agents: any[]
  onTitleChange: (v: string) => void
  onDescriptionChange: (v: string) => void
  onPriorityChange: (v: TaskPriority) => void
  onAgentIdChange: (v: string) => void
  onTagsChange: (v: string) => void
  onReviewModeChange: (v: ReviewMode) => void
  /** When to file it: now, or a scheduled task that waits on the calendar. */
  scheduleMode: ScheduleMode
  /** `datetime-local` value for every mode but `now` */
  scheduleAt: string
  onScheduleModeChange: (v: ScheduleMode) => void
  onScheduleAtChange: (v: string) => void
  onSubmit: () => void
  onPlan: () => void
  isSubmitting: boolean
  isPlanning: boolean
}

/** An agent in the picker. F244: one that can't run now says so beside its name, with why on hover. */
export function AgentOption({ agent }: { agent: any }) {
  const cantRun = cantRunLine(agent)
  return (
    <span className="flex items-center gap-1.5" title={cantRun ? agent.unavailable : undefined}>
      <PremiumIcon name={agent.premium_icon ?? null} size={14} />
      {agent.name}
      {cantRun && <span className="text-warning">· {cantRun}</span>}
    </span>
  )
}

export function QuickCreateForm(props: QuickCreateFormProps) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: -10 }}
      className="space-y-3"
    >
      <div className="space-y-2">
        <Label htmlFor="task-title" className="text-xs">Title</Label>
        <Input
          id="task-title"
          value={props.title}
          onChange={(e) => props.onTitleChange(e.target.value)}
          placeholder="What needs to be done?"
          className="h-8 text-sm"
        />
      </div>

      <div className="space-y-2">
        <Label htmlFor="task-desc" className="text-xs">Description</Label>
        <Textarea
          id="task-desc"
          value={props.description}
          onChange={(e) => props.onDescriptionChange(e.target.value)}
          placeholder="Describe the ticket or paste a prompt for AI planning..."
          className="text-sm min-h-[120px] resize-y"
        />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-2">
          <Label htmlFor="create-task-priority" className="text-xs">Priority</Label>
          <Select value={props.priority} onValueChange={(v) => props.onPriorityChange(v as TaskPriority)}>
            <SelectTrigger id="create-task-priority" className="h-8 text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="urgent">Urgent</SelectItem>
              <SelectItem value="high">High</SelectItem>
              <SelectItem value="medium">Medium</SelectItem>
              <SelectItem value="low">Low</SelectItem>
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-2">
          <Label htmlFor="create-task-agent" className="text-xs">Assign Agent</Label>
          <Select value={props.agentId} onValueChange={props.onAgentIdChange}>
            <SelectTrigger id="create-task-agent" className="h-8 text-xs"><SelectValue placeholder="Unassigned" /></SelectTrigger>
            <SelectContent>
              <SelectItem value="none">Unassigned</SelectItem>
              {(props.agents as any[]).map((agent: any) => (
                <SelectItem key={agent.id} value={String(agent.id)}>
                  <AgentOption agent={agent} />
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-2">
          <Label htmlFor="task-tags" className="text-xs">Tags (comma-separated)</Label>
          <Input
            id="task-tags"
            value={props.tags}
            onChange={(e) => props.onTagsChange(e.target.value)}
            placeholder="research, marketing"
            className="h-8 text-xs"
          />
        </div>

        <div className="space-y-2">
          <Label htmlFor="create-task-review-mode" className="text-xs">Review Mode</Label>
          <Select value={props.reviewMode} onValueChange={(v) => props.onReviewModeChange(v as ReviewMode)}>
            <SelectTrigger id="create-task-review-mode" className="h-8 text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="auto">Auto</SelectItem>
              <SelectItem value="human">Human</SelectItem>
              {/* PRD-252 R3: no LLM option until a model reviewer exists (it behaved as Human) */}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-2">
          <Label htmlFor="create-task-schedule-mode" className="text-xs">When</Label>
          <Select value={props.scheduleMode} onValueChange={(v) => props.onScheduleModeChange(v as ScheduleMode)}>
            <SelectTrigger id="create-task-schedule-mode" className="h-8 text-xs"><SelectValue /></SelectTrigger>
            <SelectContent>
              {SCHEDULE_MODE_OPTIONS.map((o) => (
                <SelectItem key={o.value} value={o.value}>{o.label}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {props.scheduleMode !== 'now' && (
          <div className="space-y-2">
            <Label htmlFor="task-schedule-at" className="text-xs">
              {props.scheduleMode === 'later' ? 'Date and time' : 'Starting'}
            </Label>
            <Input
              id="task-schedule-at"
              type="datetime-local"
              value={props.scheduleAt}
              onChange={(e) => props.onScheduleAtChange(e.target.value)}
              className="h-8 text-xs"
            />
          </div>
        )}
      </div>

      {props.scheduleMode !== 'now' && (
        <p className="text-[11px] text-muted-foreground">
          Waits on the calendar and is filed on the board when it fires
          {props.scheduleMode === 'later' ? '.' : ', every time.'}
        </p>
      )}

      <div className="flex justify-end gap-2 pt-2">
        <Button variant="outline" size="sm" onClick={props.onPlan} disabled={props.isPlanning || props.isSubmitting} className="text-xs">
          {props.isPlanning ? <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5 mr-1.5" />}
          Plan with AI
        </Button>
        <Button size="sm" onClick={props.onSubmit} disabled={props.isSubmitting || props.isPlanning} className="text-xs">
          {props.isSubmitting && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
          {props.scheduleMode === 'now' ? 'Create' : 'Schedule'}
        </Button>
      </div>
    </motion.div>
  )
}

// ============= PLANNING =============

export interface PlanningFormProps {
  planData: PlanResponse
  answers: Record<string, number>
  onAnswerChange: (questionId: string, optionIndex: number) => void
  onRefine: () => void
  onBack: () => void
  isRefining: boolean
}

export function PlanningForm({ planData, answers, onAnswerChange, onRefine, onBack, isRefining }: PlanningFormProps) {
  return (
    <motion.div
      initial={{ opacity: 0, x: 10 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 10 }}
      className="space-y-4"
    >
      {planData.questions.map((q) => (
        <div key={q.id} className="space-y-2">
          <p className="text-sm font-medium">{q.question}</p>
          <div className="space-y-1">
            {q.options.map((opt, idx) => (
              <label
                key={idx}
                className={cn(
                  'flex items-center gap-2 rounded-md border px-3 py-1.5 text-xs cursor-pointer transition-colors',
                  answers[q.id] === idx ? 'border-primary/50 bg-primary/5' : 'border-border/30 hover:border-border/60'
                )}
              >
                <input type="radio" name={q.id} checked={answers[q.id] === idx} onChange={() => onAnswerChange(q.id, idx)} className="sr-only" />
                <div className={cn(
                  'w-3 h-3 rounded-full border flex items-center justify-center',
                  answers[q.id] === idx ? 'border-primary bg-primary' : 'border-muted-foreground/40'
                )}>
                  {answers[q.id] === idx && <Check className="w-2 h-2 text-primary-foreground" />}
                </div>
                {opt}
              </label>
            ))}
          </div>
        </div>
      ))}

      <div className="flex justify-between pt-2">
        <Button variant="ghost" size="sm" onClick={onBack} className="text-xs">
          <ArrowLeft className="w-3.5 h-3.5 mr-1" /> Back
        </Button>
        <Button size="sm" onClick={onRefine} disabled={isRefining} className="text-xs">
          {isRefining ? <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5 mr-1.5" />}
          Refine
        </Button>
      </div>
    </motion.div>
  )
}

// ============= REFINED PREVIEW =============

export interface RefinedPreviewProps {
  data: RefineResponse
  onBack: () => void
  onSubmit: () => void
  isSubmitting: boolean
}

export function RefinedPreview({ data, onBack, onSubmit, isSubmitting }: RefinedPreviewProps) {
  return (
    <motion.div
      initial={{ opacity: 0, x: 10 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 10 }}
      className="space-y-3"
    >
      <div className="glass-card rounded-lg p-3 space-y-2">
        <div>
          <span className="text-[10px] uppercase tracking-wider text-muted-foreground">Title</span>
          <p className="text-sm font-medium">{data.title}</p>
        </div>
        <div>
          <span className="text-[10px] uppercase tracking-wider text-muted-foreground">Description</span>
          <p className="text-xs text-muted-foreground whitespace-pre-wrap">{data.description}</p>
        </div>
        <div className="flex items-center gap-3">
          <div>
            <span className="text-[10px] uppercase tracking-wider text-muted-foreground">Priority</span>
            <p className="text-xs capitalize">{data.priority}</p>
          </div>
          {data.suggested_tags.length > 0 && (
            <div>
              <span className="text-[10px] uppercase tracking-wider text-muted-foreground">Tags</span>
              <div className="flex gap-1 flex-wrap mt-0.5">
                {data.suggested_tags.map((tag) => (
                  <span key={tag} className="text-[10px] px-1.5 py-0.5 rounded bg-secondary/50 text-muted-foreground">{tag}</span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="flex justify-between pt-1">
        <Button variant="ghost" size="sm" onClick={onBack} className="text-xs">
          <ArrowLeft className="w-3.5 h-3.5 mr-1" /> Back
        </Button>
        <Button size="sm" onClick={onSubmit} disabled={isSubmitting} className="text-xs">
          {isSubmitting && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
          Create Ticket
        </Button>
      </div>
    </motion.div>
  )
}
