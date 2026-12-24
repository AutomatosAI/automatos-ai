'use client'

/**
 * PlaybookDialogs: a Playbook's details, the Playbook editor (new and edit) and
 * the delete confirmation, driven by `usePlaybookDialogState`. One home for the
 * three dialogs, used by the Classic library and the Studio library alike.
 */

import type { ComponentProps } from 'react'
import { toast } from 'sonner'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import {
  useDeletePlaybook,
  useSubmitPlaybookToMarketplace,
  usePlaybookSuggestions,
  usePlaybookExecutions,
} from '@/hooks/use-playbook-api'
import { CreatePlaybookModal } from './create-playbook-modal'
import { ViewPlaybookModal } from './view-playbook-modal'
import {
  playbookAddress,
  viewQueryAddress,
  type DialogPlaybook,
  type PlaybookDialogControls,
} from './playbook-dialog-state'

type ExecutionList = NonNullable<ComponentProps<typeof ViewPlaybookModal>['executions']>

const RECENT_RUNS_SHOWN = 5

export interface PlaybookDialogsProps {
  /** The open dialog and the actions that move it (`usePlaybookDialogState`). */
  dialog: PlaybookDialogControls
  /** Runs a Playbook: the details dialog's Execute. */
  onRun: (playbook: DialogPlaybook) => void
  /** Opens one of a Playbook's runs, picked in the details dialog. */
  onViewExecution: (playbook: DialogPlaybook, executionId: string) => void
  /** Called after a save, a delete, a share and a step's version made live, so the library can refresh. */
  onChanged?: () => void
  /** Called whenever the editor (new or edit) closes. */
  onCreateClosed?: () => void
}

/** The three Playbook dialogs, each open only while the state names it. */
export function PlaybookDialogs({ dialog, onRun, onViewExecution, onChanged, onCreateClosed }: PlaybookDialogsProps) {
  const { state } = dialog
  return (
    <>
      <PlaybookEditorDialog dialog={dialog} onChanged={onChanged} onCreateClosed={onCreateClosed} />
      <PlaybookDetailsDialog
        playbook={state.kind === 'view' ? state.playbook : null}
        dialog={dialog}
        onRun={onRun}
        onViewExecution={onViewExecution}
        onChanged={onChanged}
      />
      <DeletePlaybookDialog
        playbook={state.kind === 'delete' ? state.playbook : null}
        onClose={dialog.close}
        onChanged={onChanged}
      />
    </>
  )
}

interface EditorDialogProps {
  dialog: PlaybookDialogControls
  onChanged?: () => void
  onCreateClosed?: () => void
}

/** The Playbook editor: empty for a new Playbook, filled from state for an edit. */
function PlaybookEditorDialog({ dialog, onChanged, onCreateClosed }: EditorDialogProps) {
  const { state } = dialog
  const editing = state.kind === 'edit' ? state : null
  const closeEditor = () => {
    dialog.close()
    onCreateClosed?.()
  }
  return (
    <CreatePlaybookModal
      open={state.kind === 'create' || editing !== null}
      onClose={closeEditor}
      onSave={(_data, staysOpen) => {
        if (!staysOpen) closeEditor()
        onChanged?.()
      }}
      initialData={editing?.initialData}
      recipeId={editing?.playbookId || undefined}
      playbookRowId={editing?.playbookRowId}
      onStepsChanged={onChanged}
    />
  )
}

/** The runs list the API answered: a page's `items`, or a bare list. */
function executionListOf(data: unknown): ExecutionList {
  return (data as { items?: ExecutionList } | undefined)?.items || (data as ExecutionList | undefined) || []
}

/** What the marketplace submission sends: the Playbook's own values, passed through as stored. */
function marketplaceSubmissionOf(playbook: DialogPlaybook) {
  return {
    recipe_id: playbook.template_id as string,
    category: playbook.category as string | undefined,
    icon: playbook.icon as string | undefined,
  }
}

/** Shares a Playbook to the marketplace and says whether it went live or waits for approval. */
function useShareToMarketplace(onChanged?: () => void) {
  const submit = useSubmitPlaybookToMarketplace()
  return async (playbook: DialogPlaybook) => {
    try {
      const result = (await submit.mutateAsync(marketplaceSubmissionOf(playbook))) as { auto_approved?: boolean }
      if (result.auto_approved) {
        toast('Published to Marketplace', { description: 'Your playbook is now live in the marketplace!' })
      } else {
        toast('Submitted for Approval', { description: 'Your playbook has been submitted and is awaiting approval.' })
      }
      onChanged?.()
    } catch (error) {
      const message = (error as { message?: string } | null)?.message
      toast.error('Submission Failed', { description: message || 'Failed to submit playbook to marketplace' })
    }
  }
}

/** Share is offered for a Playbook of the workspace's own: not a system one, not one from the marketplace. */
function shareHandler(
  playbook: DialogPlaybook | null,
  share: (playbook: DialogPlaybook) => Promise<void>,
): (() => void) | undefined {
  if (!playbook || playbook.is_system || playbook.is_marketplace_item) return undefined
  const target: DialogPlaybook = playbook
  return () => {
    void share(target)
  }
}

interface DetailsDialogProps {
  playbook: DialogPlaybook | null
  dialog: PlaybookDialogControls
  onRun: (playbook: DialogPlaybook) => void
  onViewExecution: (playbook: DialogPlaybook, executionId: string) => void
  onChanged?: () => void
}

/** A Playbook's details, its suggestions and its recent runs, asked for only while it is open. */
function PlaybookDetailsDialog({ playbook, dialog, onRun, onViewExecution, onChanged }: DetailsDialogProps) {
  const address = playbook ? viewQueryAddress(playbook) : undefined
  const { data: suggestions } = usePlaybookSuggestions(address)
  const { data: executions, isLoading: executionsLoading } = usePlaybookExecutions(address, { limit: RECENT_RUNS_SHOWN })
  const share = useShareToMarketplace(onChanged)

  return (
    <ViewPlaybookModal
      open={playbook !== null}
      onClose={dialog.close}
      recipe={playbook}
      suggestions={suggestions}
      executions={executionListOf(executions)}
      executionsLoading={executionsLoading}
      onEdit={() => {
        if (playbook) dialog.edit(playbook)
      }}
      onExecute={() => {
        if (!playbook) return
        dialog.close()
        onRun(playbook)
      }}
      onShare={shareHandler(playbook, share)}
      onViewExecution={(executionId) => {
        if (!playbook) return
        dialog.close()
        onViewExecution(playbook, executionId)
      }}
    />
  )
}

interface DeleteDialogProps {
  playbook: DialogPlaybook | null
  onClose: () => void
  onChanged?: () => void
}

/** What the server deletes with the Playbook (orchestrator/api/workflow_recipes.py `delete_workflow_recipe`). */
const DELETE_LINE = 'Its schedule stops, and its past runs and what it learned from them are deleted. This cannot be undone.'

/** Asks before deleting a Playbook, by its name; deletes it by its address, then closes. */
function DeletePlaybookDialog({ playbook, onClose, onChanged }: DeleteDialogProps) {
  const deleteMutation = useDeletePlaybook()
  if (playbook === null) return null

  /** Rejects when it was not deleted, after saying so, which keeps the question open to try again. */
  const confirmDelete = async () => {
    try {
      const address = playbookAddress(playbook)
      if (!address) throw new Error('This Playbook has no address to delete it by.')
      await deleteMutation.mutateAsync(address)
      onChanged?.()
    } catch (error) {
      toast.error('The Playbook was not deleted', { description: error instanceof Error ? error.message : undefined })
      throw error
    }
  }

  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete the Playbook ${playbook.name ?? ''}?`}
      description={DELETE_LINE}
      onConfirm={confirmDelete}
    />
  )
}
