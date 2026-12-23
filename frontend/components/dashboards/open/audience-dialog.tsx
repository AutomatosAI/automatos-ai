'use client'

/**
 * PRD-300 §5.4 (US-212) — "Who can see it", a manager's: the two choices, each with the line that says what it
 * means, and "Save who can see it". Saved through the record (`PATCH`, `useChangeDashboard`); the server's answer goes
 * into the cached read, so the bar follows, and the outcome is said. Since 23 Dec 2026, where changes need approval,
 * showing it to everyone waits for another manager: the answer keeps it with managers and names the version that
 * waits, and the outcome says so. A refusal is said by the hook.
 */
import { useEffect, useId, useState } from 'react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group'
import { useChangeDashboard } from '@/hooks/use-dashboard-edit'
import {
  AUDIENCE_DESCRIPTION,
  CANCEL,
  EVERYONE_MEANS,
  MANAGERS_ONLY,
  SAVED_MANAGERS_ONLY,
  SAVE_WHO_CAN_SEE,
  WHO_CAN_SEE,
  everyoneIn,
  everyoneOnceApproved,
  managersOnlyMeans,
  savedEveryone,
} from '@/lib/dashboards/labels'
import type { Audience, DashboardChange, DashboardRecord } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { BAR_BUTTON } from './bar-button'

export interface AudienceDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly dashboard: DashboardRecord
  readonly workspace: string
}

function audienceOf(value: string): Audience {
  return value === 'managers' ? 'managers' : 'workspace'
}

/** What the toast says of the answer to a change of who can see it. */
function savedLine(answer: DashboardChange, asked: Audience, workspace: string): string {
  if (answer.dashboard.audience === 'workspace') return savedEveryone(workspace)
  return asked === 'workspace' && answer.waiting !== null ? everyoneOnceApproved(workspace) : SAVED_MANAGERS_ONLY
}

function Choice({ value, title, line, chosen }: { value: Audience; title: string; line: string; chosen: boolean }) {
  const id = `${useId()}-${value}`
  return (
    <label
      htmlFor={id}
      className={cn(
        'flex cursor-pointer items-start gap-2.5 rounded-lg border p-3',
        chosen ? 'border-primary shadow-[inset_0_0_0_1px_hsl(var(--primary))]' : 'border-border',
      )}
    >
      <RadioGroupItem id={id} value={value} className="mt-0.5" />
      <span className="flex flex-col gap-0.5">
        <span className="text-[13.5px] font-semibold text-foreground">{title}</span>
        <span className="text-[12.5px] text-muted-foreground">{line}</span>
      </span>
    </label>
  )
}

export function AudienceDialog({ open, onOpenChange, dashboard, workspace }: AudienceDialogProps) {
  const change = useChangeDashboard(dashboard.id)
  const [choice, setChoice] = useState<Audience>(dashboard.audience)
  useEffect(() => {
    if (open) setChoice(dashboard.audience)
  }, [open, dashboard.audience])

  const save = () =>
    change.mutate(
      { audience: choice },
      {
        onSuccess: (answer) => {
          toast.success(savedLine(answer, choice, workspace))
          onOpenChange(false)
        },
      },
    )

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-[480px]">
        <DialogHeader>
          <DialogTitle className="font-serif text-[21px] font-medium">{WHO_CAN_SEE}</DialogTitle>
          <DialogDescription className="text-[13px]">{AUDIENCE_DESCRIPTION}</DialogDescription>
        </DialogHeader>
        <RadioGroup value={choice} onValueChange={(value) => setChoice(audienceOf(value))} aria-label={WHO_CAN_SEE} className="gap-2.5">
          <Choice value="managers" title={MANAGERS_ONLY} line={managersOnlyMeans(workspace)} chosen={choice === 'managers'} />
          <Choice value="workspace" title={everyoneIn(workspace)} line={EVERYONE_MEANS} chosen={choice === 'workspace'} />
        </RadioGroup>
        <DialogFooter className="gap-2">
          <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => onOpenChange(false)}>
            {CANCEL}
          </Button>
          <Button
            type="button"
            size="sm"
            className={BAR_BUTTON}
            disabled={change.isLoading || choice === dashboard.audience}
            onClick={save}
          >
            {SAVE_WHO_CAN_SEE}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
