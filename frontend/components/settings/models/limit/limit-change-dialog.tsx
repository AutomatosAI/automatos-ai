'use client'

/**
 * PRD-287 §4.5 item 5 and D21 — the confirm for a change to the limit. Switching on and taking a model
 * off show the route's preview: the agents that would stop, by name and model, and the move to the
 * workspace's default (ticked by the person, never assumed), or the route's sentence when no move can be
 * offered. Switching on also says how the list starts, so nothing happens unseen even when no agent
 * stops. Switching off is one plain confirm. A refusal shows in the route's own sentence.
 */
import { useId, useState } from 'react'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import {
  CANCEL, LIST_STARTS_EMPTY, LIST_STARTS_WITH, NONE_WOULD_STOP, REMOVE_CONFIRM, REMOVE_TEXT, STAY_STOPPED,
  SWITCH_OFF_CONFIRM, SWITCH_OFF_TEXT, SWITCH_OFF_TITLE, SWITCH_ON_CONFIRM, SWITCH_ON_TEXT, SWITCH_ON_TITLE, WOULD_STOP,
  modelOn, moveToDefault, removeTitle,
} from './limit-copy'
import type { LimitPreview, ListedModel, PendingChange } from './limit-types'

export interface LimitChangeDialogProps {
  pending: PendingChange | null
  /** Provider slug → its label, for the agents' and the default's models. */
  labels: Readonly<Record<string, string>>
  busy: boolean
  error: string | null
  onConfirm: (moveAgents: boolean) => void
  onCancel: () => void
}

type Labels = LimitChangeDialogProps['labels']

const WORDS: Readonly<Record<PendingChange['kind'], { title: string; confirm: string }>> = {
  'switch-on': { title: SWITCH_ON_TITLE, confirm: SWITCH_ON_CONFIRM },
  'switch-off': { title: SWITCH_OFF_TITLE, confirm: SWITCH_OFF_CONFIRM },
  remove: { title: '', confirm: REMOVE_CONFIRM },
}

function titleOf(pending: PendingChange): string {
  return pending.kind === 'remove' ? removeTitle(pending.model.display_name) : WORDS[pending.kind].title
}

function textOf(pending: PendingChange): string {
  if (pending.kind === 'switch-on') return SWITCH_ON_TEXT
  return pending.kind === 'switch-off' ? SWITCH_OFF_TEXT : REMOVE_TEXT
}

function WouldStop({ preview, labels }: { preview: LimitPreview; labels: Labels }) {
  if (preview.would_stop.length === 0) return <p className="text-sm" data-testid="none-would-stop">{NONE_WOULD_STOP}</p>
  return (
    <div className="space-y-2" data-testid="would-stop">
      <p className="text-sm font-medium">{WOULD_STOP}</p>
      <ul className="space-y-1 text-sm">
        {preview.would_stop.map((agent) => (
          <li key={agent.agent_id} className="rounded-xl border border-border/30 bg-secondary/20 px-3 py-2">
            <span className="font-medium">{agent.name}</span>
            <span className="text-muted-foreground"> · {modelOn(agent.model_id, labels[agent.provider] ?? agent.provider)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

interface MoveChoiceProps {
  preview: LimitPreview
  labels: Labels
  move: boolean
  onMove: (move: boolean) => void
}

function MoveChoice({ preview, labels, move, onMove }: MoveChoiceProps) {
  const boxId = useId()
  if (preview.would_stop.length === 0) return null
  if (!preview.move_offered) {
    return preview.no_move_reason ? <p className="text-sm text-warning" data-testid="no-move-reason">{preview.no_move_reason}</p> : null
  }
  const target = preview.default
  return (
    <div className="space-y-1">
      <div className="flex items-start gap-2">
        <Checkbox id={boxId} checked={move} onCheckedChange={(checked) => onMove(checked === true)} className="mt-0.5" />
        <Label htmlFor={boxId} className="text-sm font-normal">{moveToDefault(target.model_id, labels[target.provider] ?? target.provider)}</Label>
      </div>
      {!move && <p className="text-xs text-muted-foreground">{STAY_STOPPED}</p>}
    </div>
  )
}

function ListStart({ models }: { models: readonly ListedModel[] }) {
  if (models.length === 0) return <p className="text-sm" data-testid="list-starts">{LIST_STARTS_EMPTY}</p>
  return (
    <div className="space-y-1 text-sm" data-testid="list-starts">
      <p>{LIST_STARTS_WITH}</p>
      <ul className="list-disc space-y-0.5 pl-5">
        {models.map((model) => (
          <li key={`${model.provider}:${model.model_id}`}>{modelOn(model.display_name, model.provider_label)}</li>
        ))}
      </ul>
    </div>
  )
}

function ChangeBody({ pending, labels, move, onMove }: { pending: PendingChange; labels: Labels; move: boolean; onMove: (move: boolean) => void }) {
  if (pending.kind === 'switch-off') return null
  return (
    <div className="space-y-3">
      <WouldStop preview={pending.preview} labels={labels} />
      <MoveChoice preview={pending.preview} labels={labels} move={move} onMove={onMove} />
      {pending.kind === 'switch-on' && <ListStart models={pending.startsWith} />}
    </div>
  )
}

export function LimitChangeDialog({ pending, labels, busy, error, onConfirm, onCancel }: LimitChangeDialogProps) {
  const [move, setMove] = useState(false)
  const close = () => {
    setMove(false)
    onCancel()
  }
  return (
    <Dialog open={pending !== null} onOpenChange={(open) => !open && !busy && close()}>
      <DialogContent className="rounded-2xl sm:max-w-lg" data-testid="limit-change-dialog">
        {pending && (
          <>
            <DialogHeader>
              <DialogTitle>{titleOf(pending)}</DialogTitle>
              <DialogDescription>{textOf(pending)}</DialogDescription>
            </DialogHeader>
            <ChangeBody pending={pending} labels={labels} move={move} onMove={setMove} />
            {error && <p role="alert" className="text-sm text-destructive" data-testid="limit-change-refusal">{error}</p>}
            <DialogFooter className="gap-2">
              <Button type="button" variant="outline" className="rounded-full" onClick={close} disabled={busy}>{CANCEL}</Button>
              <Button type="button" className="rounded-full" onClick={() => onConfirm(move)} disabled={busy}>
                {busy && <Loader2 className="mr-1.5 h-4 w-4 animate-spin" aria-hidden="true" />}
                {WORDS[pending.kind].confirm}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
