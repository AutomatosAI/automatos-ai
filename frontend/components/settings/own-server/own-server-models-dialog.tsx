'use client'

/**
 * PRD-285 §5.4 (US-106): "Models on your server", opened from the "Models" button on the row
 * of a saved "Your own model server" key in Settings → Models.
 *
 * It shows the host the list came from and the models the server lists, each marked added or
 * with "Add"; a form to add one (or one typed by name) with how much it reads; and the models
 * already added, each with edit and remove, which asks first (PRD-315 8.5). Every refusal (409,
 * 422, 502) is shown exactly as the backend sent it, a removal's in the question.
 *
 * The panel that holds the data hooks mounts only while the dialog is open, so the Models
 * page makes no request for it until someone opens it; closing it drops the panel's state.
 */
import { useState } from 'react'
import { toast } from 'sonner'
import { Plus, Server } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import type { CatalogModel } from '@/components/models/model-types'
import type { ApiHttpError } from '@/lib/api-client'
import { RemoveQuestion } from '../parts/remove-question'
import { AddedModelList } from './added-model-list'
import type { OwnServerModelCreate, ServerModel, ServerModelFormTarget } from './own-server-types'
import { ServerModelForm } from './server-model-form'
import { ServerModelList } from './server-model-list'
import { addedModelValues, changesOf, newModelValues } from './server-model-values'
import { useAddedServerModels, useAvailableServerModels, useOwnServerModelMutations } from './use-own-server-models'

export function OwnServerModelsDialog() {
  const [open, setOpen] = useState(false)

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="outline" size="sm" className="h-7 px-2 text-xs">
          <Server className="h-3.5 w-3.5 mr-1" />
          Models
        </Button>
      </DialogTrigger>

      <DialogContent className="sm:max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Models on your server</DialogTitle>
          <DialogDescription>
            Add the models your server runs, with how much each one reads. Your agents can then use them.
          </DialogDescription>
        </DialogHeader>
        {open && <OwnServerModelsPanel />}
      </DialogContent>
    </Dialog>
  )
}

const REMOVE_MODEL_LINE = 'Agents can no longer be given it. The model stays on your server, and you can add it here again.'

/** The dialog's body: the server's list, the form and the added models, with their data hooks. */
function OwnServerModelsPanel() {
  const [target, setTarget] = useState<ServerModelFormTarget | null>(null)
  const [refusal, setRefusal] = useState<string | null>(null)
  const [removing, setRemoving] = useState<CatalogModel | null>(null)
  const available = useAvailableServerModels()
  const added = useAddedServerModels()
  const { add, update, remove } = useOwnServerModelMutations()

  const showRefusal = (err: ApiHttpError) => setRefusal(err.message)

  function openForm(next: ServerModelFormTarget) {
    setRefusal(null)
    setTarget(next)
  }

  function handleSave(body: OwnServerModelCreate) {
    setRefusal(null)
    const done = (message: string) => () => {
      toast.success(message)
      setTarget(null)
    }
    if (target?.mode === 'edit') {
      update.mutate(
        { id: target.id, changes: changesOf(body, target.values) },
        { onSuccess: done(`${body.model_id} saved`), onError: showRefusal },
      )
      return
    }
    add.mutate(body, { onSuccess: done(`${body.model_id} added`), onError: showRefusal })
  }

  function askRemove(model: CatalogModel) {
    setRefusal(null)
    setRemoving(model)
  }

  async function removeModel(model: CatalogModel) {
    await remove.mutateAsync(model.id)
    toast.success(`${model.model_id} removed`)
  }

  return (
    <>
      {refusal && (
        <p role="alert" className="text-sm text-destructive" data-testid="own-server-refusal">
          {refusal}
        </p>
      )}

      {target ? (
        <ServerModelForm
          key={target.mode === 'edit' ? `edit-${target.id}` : `add-${target.values.model_id}`}
          target={target}
          busy={add.isLoading || update.isLoading}
          onSave={handleSave}
          onCancel={() => {
            setRefusal(null)
            setTarget(null)
          }}
        />
      ) : (
        <div className="space-y-6 py-2">
          <section className="space-y-2">
            <h4 className="text-sm font-medium">On your server</h4>
            <ServerModelList
              available={available}
              onAdd={(model: ServerModel) =>
                openForm({ mode: 'add', values: newModelValues(model.model_id, model.context_window) })
              }
            />
            <Button variant="outline" size="sm" onClick={() => openForm({ mode: 'add', values: newModelValues() })}>
              <Plus className="h-3.5 w-3.5 mr-1" />
              Add a model by name
            </Button>
          </section>
          <section className="space-y-2">
            <h4 className="text-sm font-medium">Added</h4>
            <AddedModelList
              models={added.models}
              isLoading={added.isLoading}
              removingId={remove.isLoading ? remove.variables ?? null : null}
              onEdit={(model) => openForm({ mode: 'edit', id: model.id, values: addedModelValues(model) })}
              onRemove={askRemove}
            />
          </section>
        </div>
      )}

      {removing && (
        <RemoveQuestion
          title={`Remove ${removing.model_id}?`}
          description={REMOVE_MODEL_LINE}
          refusalTestId="own-server-refusal"
          onRemove={() => removeModel(removing)}
          onClose={() => setRemoving(null)}
        />
      )}
    </>
  )
}
