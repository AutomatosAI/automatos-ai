'use client'

import { useState } from 'react'
import { CheckCircle, Clock, RefreshCw, Zap } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import type { FailedDocument, ProcessingDocument, QueueStatus } from '@/hooks/use-processing-queue-api'

import { openingList, type DocumentCounts, type DocumentList } from '../sections/document-status'

import { ActiveRow } from './active-row'
import { FailedRow, FinishedRow, WaitingRow } from './document-rows'
import { EmptyCard, ListedDocuments } from './listed-documents'
import { FAILED_WITHOUT_REASON, queueEmptyText } from './processing-copy'
import type { ProcessingRuns } from './use-processing-runs'

/** The server's own page for the lists a person works through, and the ten the Completed list opens with. */
const WORK_PAGE = 100
const FINISHED_PAGE = 10

const LISTS: ReadonlyArray<{ readonly list: DocumentList; readonly label: string }> = [
  { list: 'waiting', label: 'Processing Queue' },
  { list: 'processing', label: 'Active Processing' },
  { list: 'finished', label: 'Completed' },
  { list: 'failed', label: 'Failed' },
]

interface ProcessingListsProps {
  readonly team: string | null
  readonly counts: DocumentCounts
  readonly queue: QueueStatus | null
  readonly runs: ProcessingRuns
  readonly onOpenDocument: (documentId: number) => void
}

function WaitingList({ team, counts, runs }: ProcessingListsProps) {
  return (
    <>
      <div className="flex justify-between items-center">
        <h3 className="text-lg font-semibold">Processing Queue ({counts.waiting.count.toLocaleString()})</h3>
        <Button onClick={() => void runs.refresh()} disabled={runs.busy} size="sm" variant="outline">
          <RefreshCw className={`w-4 h-4 mr-2${runs.refreshing ? ' animate-spin' : ''}`} />
          {runs.refreshing ? 'Refreshing…' : 'Refresh'}
        </Button>
      </div>
      {counts.waiting.count === 0 ? (
        <EmptyCard icon={Clock} title="No documents in queue" text={queueEmptyText(counts)} />
      ) : (
        <ListedDocuments
          team={team}
          listed={counts.waiting}
          pageSize={WORK_PAGE}
          row={(document) => <WaitingRow document={document} onRun={runs.run} busy={runs.busy} />}
        />
      )}
    </>
  )
}

/** The live queue's documents while it has any; between its reads, the ones the list names as processing. */
function ActiveList({ team, counts, live }: Pick<ProcessingListsProps, 'team' | 'counts'> & { live: readonly ProcessingDocument[] }) {
  const count = live.length || counts.processing.count
  return (
    <>
      <h3 className="text-lg font-semibold">Currently Processing ({count.toLocaleString()})</h3>
      {live.map((document, index) => <ActiveRow key={document.document_id} document={document} index={index} />)}
      {live.length === 0 && counts.processing.count > 0 && (
        <ListedDocuments
          team={team}
          listed={counts.processing}
          pageSize={WORK_PAGE}
          row={(document, index) => <ActiveRow document={{ filename: document.filename }} index={index} />}
        />
      )}
      {count === 0 && <EmptyCard icon={Zap} title="No active processing" text="No documents are currently being processed" />}
    </>
  )
}

function FinishedList({ team, counts, onOpenDocument }: ProcessingListsProps) {
  return (
    <>
      <h3 className="text-lg font-semibold">Completed ({counts.finished.count.toLocaleString()})</h3>
      {counts.finished.count === 0 ? (
        <EmptyCard icon={CheckCircle} title="No completed documents" text="Completed documents will appear here" />
      ) : (
        <ListedDocuments
          team={team}
          listed={counts.finished}
          pageSize={FINISHED_PAGE}
          row={(document) => <FinishedRow document={document} onOpen={onOpenDocument} />}
        />
      )}
    </>
  )
}

function FailedList({ team, counts, queue, runs }: ProcessingListsProps) {
  // The list has no reasons; the queue's own answer names them for the latest failures.
  const reasons = new Map((queue?.failed ?? []).map((failed: FailedDocument) => [failed.document_id, failed.error]))
  return (
    <>
      <h3 className="text-lg font-semibold">Failed Processing ({counts.failed.count.toLocaleString()})</h3>
      {counts.failed.count === 0 ? (
        <EmptyCard icon={CheckCircle} tone="text-success" title="No failed processing" text="No document has failed" />
      ) : (
        <ListedDocuments
          team={team}
          listed={counts.failed}
          pageSize={WORK_PAGE}
          row={(document) => (
            <FailedRow document={document} reason={reasons.get(document.id) || FAILED_WITHOUT_REASON} onRun={runs.run} busy={runs.busy} />
          )}
        />
      )}
    </>
  )
}

/** The four lists, open on the one the tab's count is about (PRD-315 2.16). */
export function ProcessingLists(props: ProcessingListsProps) {
  const { counts, queue } = props
  // Chosen once, on opening: a retry that empties Failed does not move the person to another list.
  const [list, setList] = useState<string>(() => openingList(counts))
  return (
    <Tabs value={list} onValueChange={setList} className="space-y-6">
      <TabsList>
        {LISTS.map((entry) => (
          <TabsTrigger key={entry.list} value={entry.list}>
            {counts[entry.list].count > 0 ? `${entry.label} (${counts[entry.list].count.toLocaleString()})` : entry.label}
          </TabsTrigger>
        ))}
      </TabsList>
      <TabsContent value="waiting" className="space-y-4"><WaitingList {...props} /></TabsContent>
      <TabsContent value="processing" className="space-y-4">
        <ActiveList team={props.team} counts={counts} live={queue?.processing ?? []} />
      </TabsContent>
      <TabsContent value="finished" className="space-y-4"><FinishedList {...props} /></TabsContent>
      <TabsContent value="failed" className="space-y-4"><FailedList {...props} /></TabsContent>
    </Tabs>
  )
}
