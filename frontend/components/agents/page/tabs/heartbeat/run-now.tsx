'use client'

/** PRD-290 §4.3 — Run now, with the one quiet line when it would run without the unsaved changes. */
import { Loader2, Play } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { RUN_FAILED, RUN_NOW, RUN_USES_SAVED, RUNNING } from './heartbeat-copy'
import type { RunHeartbeat } from './use-run-heartbeat'

export function RunNow({ runner, unsaved }: { runner: RunHeartbeat; unsaved: boolean }) {
  return (
    <div className="flex flex-wrap items-center gap-3 pt-4 border-t border-border/30">
      <Button variant="outline" size="sm" onClick={() => { void runner.run() }} disabled={runner.running}>
        {runner.running ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Play className="w-4 h-4 mr-2" />}
        {runner.running ? RUNNING : RUN_NOW}
      </Button>
      {unsaved && <p className="text-xs text-muted-foreground">{RUN_USES_SAVED}</p>}
      {runner.failed && <p role="alert" className="text-xs text-destructive">{RUN_FAILED}</p>}
    </div>
  )
}
