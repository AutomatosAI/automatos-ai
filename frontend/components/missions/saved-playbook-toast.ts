/** What a person reads when a Mission is saved as a Playbook, with the way to it (PRD-319 US-101). */
import { toast } from 'sonner'

import type { SaveAsRoutineResponse } from '@/types/missions'

/** The address that opens a Playbook: its Run dialog in Studio, the Playbooks tab in Classic. */
function playbookHref(playbookId: number): string {
  return `/assignments?tab=playbooks&id=${playbookId}`
}

/** What is left to do before the Playbook runs, when a step's agent could not be kept. */
function missingAgents(steps: number[]): string | undefined {
  if (steps.length === 0) return undefined
  if (steps.length === 1) return `Step ${steps[0]} has no agent. Choose one before you run it.`
  const named = `${steps.slice(0, -1).join(', ')} and ${steps[steps.length - 1]}`
  return `Steps ${named} have no agent. Choose one for each before you run it.`
}

export function toastSavedAsPlaybook(saved: SaveAsRoutineResponse, open: (href: string) => void): void {
  const steps = `${saved.task_count} ${saved.task_count === 1 ? 'step' : 'steps'}`
  toast.success(`Playbook "${saved.name}" saved with ${steps}`, {
    description: missingAgents(saved.steps_without_agent),
    action: { label: 'Open Playbook', onClick: () => open(playbookHref(saved.playbook_id)) },
  })
}
