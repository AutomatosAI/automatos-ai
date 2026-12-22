'use client'

/**
 * PRD-315 8.5: what the Knowledge page asks before it deletes a code project, a database source, an example its SQL is
 * learned from, or something extracted from a document, by name. `onDelete` rejects when the server refused, after
 * saying so, which keeps the question open to try again.
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'

interface QuestionProps<Target> {
  /** What is asked about; null while nothing is. */
  readonly target: Target | null
  readonly onClose: () => void
  readonly onDelete: (target: Target) => Promise<void>
}

/** The server deletes the project's symbols, links and searches with it (api/codegraph.py). */
export function DeleteProjectQuestion<Project extends { readonly name: string }>({ target, onClose, onDelete }: QuestionProps<Project>) {
  if (target === null) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete the project ${target.name}?`}
      description="Its index is deleted: every file, function and connection read from the code, and the searches made in it. The repository itself is not touched. This cannot be undone."
      onConfirm={() => onDelete(target)}
    />
  )
}

/** The server deletes what it read of the database, never the database (api/database_knowledge.py). */
export function DeleteDatabaseQuestion<Source extends { readonly name: string }>({ target, onClose, onDelete }: QuestionProps<Source>) {
  if (target === null) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete the database source ${target.name}?`}
      description="What was read of its tables, its query history and its semantic layer are deleted with it. The database itself is not touched. This cannot be undone."
      onConfirm={() => onDelete(target)}
    />
  )
}

export function DeleteExampleQuestion<Example extends { readonly question: string }>({ target, onClose, onDelete }: QuestionProps<Example>) {
  if (target === null) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete the training example “${target.question}”?`}
      description="Its SQL is no longer used to answer questions like it. This cannot be undone."
      onConfirm={() => onDelete(target)}
    />
  )
}

export function DeleteItemQuestion<Item extends { readonly title: string }>({ target, onClose, onDelete }: QuestionProps<Item>) {
  if (target === null) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete ${target.title}?`}
      description="It is taken out of your knowledge, and agents can no longer find it. This cannot be undone."
      onConfirm={() => onDelete(target)}
    />
  )
}
