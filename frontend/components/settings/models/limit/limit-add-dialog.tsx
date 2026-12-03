'use client'

/**
 * PRD-287 §4.5 item 5 — "Add models": the several-at-once form (`ModelMultiPicker`) over every model the
 * workspace can see, leaving out those already on the list. Under the limit the catalogue marks every
 * other model `outside_limit`; that reason does not bar ticking it here, since adding it is how it comes
 * in. Adding stops nothing, so the route needs no preview. A refusal shows in the route's own sentence.
 */
import { useState } from 'react'
import { Loader2, Plus } from 'lucide-react'
import { toast } from 'sonner'

import { ModelMultiPicker } from '@/components/models/model-multi-picker'
import { REASON_OUTSIDE_LIMIT } from '@/components/models/model-types'
import type { ModelRoute } from '@/components/models/model-types'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { ADDED, ADD_DESCRIPTION, ADD_MODELS, ADD_PICKER_LABEL, ADD_TITLE, CANCEL, addChosen } from './limit-copy'
import type { ListedModel } from './limit-types'
import { messageOf } from './use-limit-change'
import { addToLimit } from './use-model-limit'

export interface LimitAddDialogProps {
  /** The models on the list now: not offered again. */
  listed: readonly ListedModel[]
  /** After the add: read the limit and the catalogue again. */
  onAdded: () => void
}

export function LimitAddDialog({ listed, onAdded }: LimitAddDialogProps) {
  const [open, setOpen] = useState(false)
  const [routes, setRoutes] = useState<ModelRoute[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const change = (next: boolean) => {
    if (busy) return
    setOpen(next)
    setRoutes([])
    setError(null)
  }

  const add = async () => {
    setBusy(true)
    setError(null)
    try {
      await addToLimit(routes)
      toast.success(ADDED)
      setOpen(false)
      setRoutes([])
      onAdded()
    } catch (refusal) {
      setError(messageOf(refusal))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={change}>
      <Button type="button" variant="outline" size="sm" className="rounded-full" onClick={() => change(true)}>
        <Plus className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
        {ADD_MODELS}
      </Button>
      <DialogContent size="md" className="rounded-2xl" data-testid="limit-add-dialog">
        <DialogHeader>
          <DialogTitle>{ADD_TITLE}</DialogTitle>
          <DialogDescription>{ADD_DESCRIPTION}</DialogDescription>
        </DialogHeader>
        {open && (
          <ModelMultiPicker
            label={ADD_PICKER_LABEL}
            purpose="list"
            value={routes}
            onChange={setRoutes}
            hide={listed}
            tickableReason={REASON_OUTSIDE_LIMIT}
          />
        )}
        {error && <p role="alert" className="text-sm text-destructive" data-testid="limit-add-refusal">{error}</p>}
        <DialogFooter className="gap-2">
          <Button type="button" variant="outline" className="rounded-full" onClick={() => change(false)} disabled={busy}>{CANCEL}</Button>
          <Button type="button" className="rounded-full" onClick={() => void add()} disabled={busy || routes.length === 0}>
            {busy && <Loader2 className="mr-1.5 h-4 w-4 animate-spin" aria-hidden="true" />}
            {addChosen(routes.length)}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
