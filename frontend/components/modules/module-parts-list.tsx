'use client'

/**
 * PRD-288 Wave 1 — a module's parts: the socket each fills, its form, its file names, and, for a part
 * left out, the module it waits for (§9.1 "Needs"). Settings › Modules' "Switch on" dialog and the
 * module's plain page both list them through this.
 */
import { NO_PARTS } from '@/lib/modules/labels'
import { leftOutSentence, partTitle } from '@/lib/modules/parts'
import type { ModulePart } from '@/lib/modules/types'

export function ModulePartsList({ parts }: { parts: readonly ModulePart[] }) {
  if (parts.length === 0) return <p className="text-xs text-muted-foreground">{NO_PARTS}</p>
  return (
    <ul className="space-y-2" data-testid="module-parts">
      {parts.map((part, index) => {
        const leftOut = leftOutSentence(part)
        return (
          <li key={index} className="space-y-0.5 text-sm">
            <span className="font-medium text-foreground">{partTitle(part)}</span>
            {part.files.length > 0 && (
              <span className="block truncate font-mono text-xs text-muted-foreground">{part.files.join(', ')}</span>
            )}
            {leftOut && (
              <span className="block text-xs text-muted-foreground" data-testid="module-part-left-out">
                {leftOut}
              </span>
            )}
          </li>
        )
      })}
    </ul>
  )
}
