/** What a person reads when a Mission is saved as a Playbook, with the way to it (PRD-319 US-101). */
import { toast } from 'sonner'

import type { SaveAsRoutineResponse } from '@/types/missions'

/** The address that opens a Playbook: its Run dialog in Studio, the Playbooks tab in Classic. */
function playbookHref(playbookId: number): string {
  return `/assignments?tab=playbooks&id=${playbookId}`
}

export function toastSavedAsPlaybook(saved: SaveAsRoutineResponse, open: (href: string) => void): void {
  const steps = `${saved.task_count} ${saved.task_count === 1 ? 'step' : 'steps'}`
  toast.success(`Playbook "${saved.name}" saved with ${steps}`, {
    action: { label: 'Open Playbook', onClick: () => open(playbookHref(saved.playbook_id)) },
  })
}
