'use client'

/**
 * PRD-298 §4.8: the step builder's review gate, and the error handling it must agree with.
 * A gate is offered on every agent step that has an earlier agent step to send work back to
 * (so never on step 1). A gate step may not "Skip Step" on error: with the gate on, that
 * option is disabled; with "Skip Step" chosen, the gate's switch is disabled and says why.
 */
import { useFormContext } from 'react-hook-form'
import { toast } from 'sonner'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import type { PlaybookFormStep, PlaybookFormValues } from '../create-playbook-modal'
import { defaultGate, gateTargets, loopsOf, regateAfterEdit, withGate } from './gate-rules'
import { REVIEW_GATE_MAX_LOOPS, REVIEW_GATE_MIN_LOOPS, SKIP_ERROR_HANDLING, type ReviewGate } from './types'

const SELECT_CLASS =
  'w-full mt-1 bg-secondary/50 rounded-xl border border-border/30 px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-primary/50 appearance-none cursor-pointer'

const ERROR_HANDLING_OPTIONS = [
  { value: 'stop', label: 'Stop Execution' },
  { value: SKIP_ERROR_HANDLING, label: 'Skip Step' },
  { value: 'retry', label: 'Retry Step' },
  { value: 'fallback', label: 'Use Fallback' },
]

const LOOP_CHOICES = Array.from(
  { length: REVIEW_GATE_MAX_LOOPS - REVIEW_GATE_MIN_LOOPS + 1 },
  (_, i) => REVIEW_GATE_MIN_LOOPS + i,
)

/** An agent, as far as naming a step needs. */
export interface NamedAgent {
  id: number | string
  name: string
}

/** "Step 2 (Writer)": a step named the way the step builder names it. */
export function stepLabel(step: PlaybookFormStep, agents: readonly NamedAgent[]): string {
  if (!step.agent_id) return `Step ${step.order}`
  const agent = agents.find((a) => String(a.id) === String(step.agent_id))
  return `Step ${step.order} (${agent?.name || 'Agent'})`
}

/**
 * The steps after a move or a removal, with every gate still valid: a gate follows the step it
 * sent work back to, and one that can no longer work is cleared, with a notice saying so.
 */
export function keepGatesValid(before: readonly PlaybookFormStep[], after: readonly PlaybookFormStep[]): PlaybookFormStep[] {
  const { steps, cleared } = regateAfterEdit(before, after)
  if (cleared.length > 0) {
    const which = cleared.length === 1 ? `step ${cleared[0]}` : `steps ${cleared.join(', ')}`
    toast('Review gate cleared', {
      description: `The review gate on ${which} was turned off: the step it sent work back to is no longer an earlier step.`,
    })
  }
  return steps
}

/** The step's error handling. "Skip Step" is disabled while the step has a review gate. */
export function ErrorHandlingField({ index }: { index: number }) {
  const methods = useFormContext<PlaybookFormValues>()
  const steps = methods.watch('steps')
  const step = steps[index]
  if (!step) return null
  const gated = Boolean(step.review_gate)
  const fieldId = `error-handling-${step.step_id}`
  const choose = (value: string) =>
    methods.setValue('steps', steps.map((s, i) => (i === index ? { ...s, error_handling: value } : s)))
  return (
    <div>
      <Label htmlFor={fieldId} className="text-xs text-muted-foreground">Error Handling</Label>
      <select
        id={fieldId}
        value={step.error_handling}
        onChange={(e) => choose(e.target.value)}
        aria-describedby={gated ? `${fieldId}-gate` : undefined}
        className={SELECT_CLASS}
      >
        {ERROR_HANDLING_OPTIONS.map((opt) => (
          <option key={opt.value} value={opt.value} disabled={gated && opt.value === SKIP_ERROR_HANDLING}>
            {opt.label}
          </option>
        ))}
      </select>
      {gated && (
        <p id={`${fieldId}-gate`} className="text-[10px] text-muted-foreground mt-1">
          &quot;Skip Step&quot; is off while this step has a review gate: a review that fails to run must stop the run.
        </p>
      )}
    </div>
  )
}

interface GateFieldsProps {
  idBase: string
  gate: ReviewGate
  targets: readonly PlaybookFormStep[]
  agents: readonly NamedAgent[]
  onChange: (gate: ReviewGate) => void
}

/** Where the work goes back to, and how many times. */
function GateFields({ idBase, gate, targets, agents, onChange }: GateFieldsProps) {
  return (
    <div className="grid grid-cols-2 gap-3">
      <div>
        <Label htmlFor={`${idBase}-target`} className="text-xs text-muted-foreground">Send the work back to</Label>
        <select
          id={`${idBase}-target`}
          value={gate.send_back_to}
          onChange={(e) => onChange({ ...gate, send_back_to: Number(e.target.value) })}
          className={SELECT_CLASS}
        >
          {targets.map((s) => (
            <option key={s.step_id} value={s.order}>{stepLabel(s, agents)}</option>
          ))}
        </select>
      </div>
      <div>
        <Label htmlFor={`${idBase}-loops`} className="text-xs text-muted-foreground">How many times</Label>
        <select
          id={`${idBase}-loops`}
          value={loopsOf(gate)}
          onChange={(e) => onChange({ ...gate, max_loops: Number(e.target.value) })}
          className={SELECT_CLASS}
        >
          {LOOP_CHOICES.map((n) => (
            <option key={n} value={n}>{n}</option>
          ))}
        </select>
      </div>
    </div>
  )
}

/** The review gate on the step at `index`; nothing when the step has no earlier agent step. */
export function ReviewGateControl({ index, agents }: { index: number; agents: readonly NamedAgent[] }) {
  const methods = useFormContext<PlaybookFormValues>()
  const steps = methods.watch('steps')
  const step = steps[index]
  const targets = step ? gateTargets(steps, step) : []
  if (!step || targets.length === 0) return null

  const gate = step.review_gate
  const blockedBySkip = !gate && step.error_handling === SKIP_ERROR_HANDLING
  const setGate = (next: ReviewGate | undefined) => methods.setValue('steps', withGate(steps, index, next))
  const idBase = `review-gate-${step.step_id}`
  const describedBy = blockedBySkip ? `${idBase}-help ${idBase}-skip` : `${idBase}-help`

  return (
    <div className="space-y-2 pt-1">
      <div className="flex items-start justify-between gap-3">
        <div>
          <Label htmlFor={idBase} className="text-xs text-muted-foreground">Review gate</Label>
          <p id={`${idBase}-help`} className="text-[10px] text-muted-foreground mt-1">
            If this step asks for changes, the work goes back to the chosen step with its findings. After the last
            time, the run stops and asks you.
          </p>
        </div>
        <Switch
          id={idBase}
          checked={Boolean(gate)}
          disabled={blockedBySkip}
          aria-describedby={describedBy}
          onCheckedChange={(on) => setGate(on ? defaultGate(steps, index) : undefined)}
        />
      </div>
      {blockedBySkip && (
        <p id={`${idBase}-skip`} className="text-[10px] text-muted-foreground">
          Not available with &quot;Skip Step&quot; error handling: a review that fails to run must stop the run.
        </p>
      )}
      {gate && <GateFields idBase={idBase} gate={gate} targets={targets} agents={agents} onChange={setGate} />}
    </div>
  )
}
