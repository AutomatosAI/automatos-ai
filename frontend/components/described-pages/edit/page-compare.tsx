'use client'

/**
 * PRD-288 Wave 3 (§11.6) — the comparison: what differs between the shown version and the default
 * (or the version that waits), as a list of plain sentences. The two documents are not shown as
 * raw JSON unless "Show the two documents" is pressed.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useModulePageComparison, type CompareAgainst } from '@/hooks/use-module-page-edit'
import { describeChanges } from '@/lib/described-pages/edit/describe-changes'
import {
  CLOSE,
  COMPARE_FAILED,
  COMPARE_LOADING,
  COMPARE_NOTHING,
  COMPARE_TITLE,
  HIDE_DOCUMENTS,
  SHOW_DOCUMENTS,
} from '@/lib/described-pages/edit/labels'
import type { PageComparison } from '@/lib/described-pages/types'

const JSON_INDENT = 2

function Documents({ comparison }: { comparison: PageComparison }) {
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      {[comparison.left, comparison.right].map((side) => (
        <div key={side.name}>
          <p className="text-xs font-medium text-foreground">{side.name}</p>
          <pre className="max-h-64 overflow-auto rounded-md border border-border bg-card p-2 text-xs text-foreground">
            {JSON.stringify(side.document, null, JSON_INDENT)}
          </pre>
        </div>
      ))}
    </div>
  )
}

function Body({ comparison }: { comparison: PageComparison }) {
  const [raw, setRaw] = useState(false)
  const sentences = describeChanges(comparison)
  return (
    <div className="space-y-3">
      <p className="text-xs text-muted-foreground">
        {comparison.left.name} beside {comparison.right.name}
      </p>
      {sentences.length === 0 ? (
        <p className="text-sm text-foreground">{COMPARE_NOTHING}</p>
      ) : (
        <ul className="list-disc space-y-1 pl-5 text-sm text-foreground" data-testid="page-changes">
          {sentences.map((sentence) => (
            <li key={sentence}>{sentence}</li>
          ))}
        </ul>
      )}
      <Button size="sm" variant="outline" onClick={() => setRaw((value) => !value)}>
        {raw ? HIDE_DOCUMENTS : SHOW_DOCUMENTS}
      </Button>
      {raw && <Documents comparison={comparison} />}
    </div>
  )
}

interface PageCompareProps {
  readonly moduleId: string
  readonly pageId: string
  readonly against: CompareAgainst
  readonly onClose: () => void
}

export function PageCompare({ moduleId, pageId, against, onClose }: PageCompareProps) {
  const query = useModulePageComparison(moduleId, pageId, against)
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl" data-testid="page-compare">
        <DialogHeader>
          <DialogTitle>{COMPARE_TITLE}</DialogTitle>
        </DialogHeader>
        {query.isLoading && <p className="text-sm text-muted-foreground">{COMPARE_LOADING}</p>}
        {query.isError && <p role="alert" className="text-sm text-destructive">{COMPARE_FAILED}</p>}
        {query.data && <Body comparison={query.data} />}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>{CLOSE}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
