'use client'

/**
 * PRD-315, Wave 1 acceptance — what is typed in a card and not saved yet, for the fields that save on their own (a
 * key, an address): so the card, and the card it sits in, say "Unsaved" while they are closed. The rows the section's
 * Save sends are the draft's (`useDraft`), not these.
 */
import { useCallback, useEffect, useState } from 'react'

export interface UnsavedParts {
  /** The parts holding something typed and not saved. */
  readonly unsaved: readonly string[]
  /** Says whether a part holds something. Keeps its identity. */
  readonly report: (part: string, holds: boolean) => void
}

const NONE: readonly string[] = []

function withPart(parts: readonly string[], part: string, holds: boolean): readonly string[] {
  if (parts.includes(part) === holds) return parts
  return holds ? [...parts, part] : parts.filter((other) => other !== part)
}

export function useUnsavedParts(): UnsavedParts {
  const [unsaved, setUnsaved] = useState<readonly string[]>(NONE)
  const report = useCallback((part: string, holds: boolean) => setUnsaved((now) => withPart(now, part, holds)), [])
  return { unsaved, report }
}

/** Reports a part while it is drawn, and clears it when it goes. */
export function useReportUnsaved(report: UnsavedParts['report'], part: string, holds: boolean): void {
  useEffect(() => {
    report(part, holds)
    return () => report(part, false)
  }, [report, part, holds])
}

/** `onTyped` for a secret's field: the part holds something while the field is not empty. Keeps its identity. */
export function useTypedReport(report: UnsavedParts['report'], part: string): (value: string) => void {
  return useCallback((value: string) => report(part, value.trim() !== ''), [report, part])
}
