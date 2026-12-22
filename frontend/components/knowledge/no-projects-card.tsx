'use client'

import { FileCode, Github, Loader2 } from 'lucide-react'

import { EmptyState, ErrorState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'

/** The read of the projects: under way, answered, or refused. */
export type ProjectsRead = 'reading' | 'read' | 'failed'

interface NoProjectsCardProps {
  readonly read: ProjectsRead
  readonly error: string | null
  readonly onIndex: () => void
  readonly onRetry: () => void
}

function IndexButton({ onIndex }: Pick<NoProjectsCardProps, 'onIndex'>) {
  return (
    <Button onClick={onIndex}>
      <Github className="w-4 h-4 mr-2" />
      Index GitHub Repo
    </Button>
  )
}

/**
 * CodeGraph with no project to show: one card with the button that adds the first, in place of figures at zero and
 * tabs with nothing in them (PRD-315 3.7). "No projects yet" waits for the server to say so; a failed read says that.
 */
export function NoProjectsCard({ read, error, onIndex, onRetry }: NoProjectsCardProps) {
  if (read === 'reading') {
    return (
      <div className="flex items-center justify-center py-12">
        <Loader2 className="w-6 h-6 animate-spin text-primary" />
        <span className="ml-2 text-sm text-muted-foreground">Loading projects...</span>
      </div>
    )
  }
  return (
    <Card className="glass-card">
      {read === 'failed' ? (
        <ErrorState
          title="Unable to load your projects"
          error={error ?? undefined}
          action={(
            <div className="flex flex-wrap justify-center gap-2">
              <Button variant="outline" onClick={onRetry}>Try again</Button>
              <IndexButton onIndex={onIndex} />
            </div>
          )}
        />
      ) : (
        <EmptyState
          icon={FileCode}
          title="No projects yet"
          description="Index your first GitHub repository to get started"
          action={<IndexButton onIndex={onIndex} />}
        />
      )}
    </Card>
  )
}
