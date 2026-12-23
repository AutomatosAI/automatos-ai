'use client'

import type { ReactNode } from 'react'
import { ArrowLeft, Loader2, Maximize2, Minimize2, Square } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared/page-header'

/** What the page of a Playbook run says it does: only what it really does (PRD-315 2.32). */
export const PLAYBOOK_RUN_LEDE =
  'Each step of this run and what it produced. The page updates by itself, and you can cancel the run while it is going.'

const RUN_WORDS: Readonly<Record<string, string>> = {
  pending: 'Starting',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

interface ExecutionHeaderProps {
  readonly title: string
  readonly lede?: string
  readonly eyebrow?: string
  readonly onBack: () => void
  readonly isFullscreen: boolean
  readonly onToggleFullscreen: () => void
  /** The run's state and its buttons, before the fullscreen button. */
  readonly children?: ReactNode
}

/** The one header of the run viewer: Back, the name of what runs, its state and its buttons. */
export function ExecutionHeader({
  title,
  lede,
  eyebrow,
  onBack,
  isFullscreen,
  onToggleFullscreen,
  children,
}: ExecutionHeaderProps) {
  const Icon = isFullscreen ? Minimize2 : Maximize2
  return (
    <div className="shrink-0 px-6 pt-3" data-testid="execution-header">
      <Button variant="ghost" size="sm" onClick={onBack} className="-ml-3 mb-1 gap-2">
        <ArrowLeft className="w-4 h-4" aria-hidden="true" />
        Back
      </Button>
      <PageHeader
        title={title}
        titleAccent=""
        eyebrow={eyebrow}
        lede={lede}
        actions={
          <>
            {children}
            <Button
              aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
              variant="ghost"
              size="icon"
              onClick={onToggleFullscreen}
            >
              <Icon className="w-4 h-4" aria-hidden="true" />
            </Button>
          </>
        }
      />
    </div>
  )
}

interface PlaybookRunStateProps {
  readonly status?: string
  readonly isRunning: boolean
  readonly onCancel: () => void
}

/** A Playbook run's state in a word, with Cancel while it is going. */
export function PlaybookRunState({ status, isRunning, onCancel }: PlaybookRunStateProps) {
  if (!isRunning) {
    return status ? <Badge variant="outline">{RUN_WORDS[status] ?? status}</Badge> : null
  }
  return (
    <>
      <Badge variant="outline" className="bg-primary/10 text-primary border-primary/30">
        <Loader2 className="w-3 h-3 mr-2 animate-spin text-[hsl(var(--info))]" aria-hidden="true" />
        {RUN_WORDS[status ?? 'pending'] ?? RUN_WORDS.running}
      </Badge>
      <Button
        variant="outline"
        size="sm"
        className="text-destructive hover:text-destructive/80"
        onClick={onCancel}
      >
        <Square className="w-4 h-4 mr-2" aria-hidden="true" />
        Cancel
      </Button>
    </>
  )
}
