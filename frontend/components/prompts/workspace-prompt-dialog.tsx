'use client'

/**
 * PRD-307 §4.3 — one of a workspace's own prompts, opened over the page that edits it: its text (saved as a new draft),
 * its versions with who changed what and why, its test cases, its tests and Compare. They are the parts of Settings →
 * Prompts on the same calls (`lib/api/system-prompts.ts`), so both screens work alike; `PromptPlace` tells them they
 * are in a dialog, where a test run opens in place and there is no default to reset to.
 *
 * The dialog has its own draft, apart from the page's: the page's Save never sends what is typed here. Closing with a
 * text or a test case not saved asks first. `onClose` gets the words that went live while it was open, or null.
 *
 * The prompt is read by the target asked for and then called by the one answered: `auto` is a different agent in each
 * workspace, and what was read under a name two workspaces share must not be kept for the other.
 */
import { useCallback, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { SECTION_COLUMNS } from '@/components/settings/parts/section-frame'
import { refusalSentence, type OpenedPrompt } from '@/components/settings/sections/prompts/prompt-model'
import { PROMPT_AREAS, PromptOpenBody } from '@/components/settings/sections/prompts/prompt-open'
import { PromptOpenSide } from '@/components/settings/sections/prompts/prompt-open-side'
import { PromptPlaceProvider, type PromptPlace } from '@/components/settings/sections/prompts/prompt-place'
import { promptKeys } from '@/components/settings/sections/prompts/prompt-queries'
import { FailedLine } from '@/components/settings/sections/prompts/status-lines'
import { useTestRun } from '@/components/settings/sections/prompts/use-test-run'
import { TabColumns } from '@/components/shared/page/columns'
import { DraftProvider, useDraft } from '@/components/shared/page/draft/draft-registry'
import { LeaveDialog } from '@/components/shared/page/draft/leave-dialog'
import { SkeletonCard } from '@/components/shared/page/load-states'
import { unsavedQuestion } from '@/components/shared/page/page-copy'
import type { ApiHttpError } from '@/lib/api-client'
import {
  getWorkspacePrompt, workspacePromptId, type WorkspacePrompt, type WorkspacePromptKind,
} from '@/lib/api/workspace-prompts'

import { CLOSE_TITLE, READ_FAILED, TYPED_BEHIND, VERSIONS_AND_TESTS, dialogLine } from './copy'

const CLOSE_DIALOG_TEST_ID = 'workspace-prompt-close-dialog'

export interface WorkspacePromptDialogProps {
  readonly kind: WorkspacePromptKind
  readonly target: string
  readonly readOnly: boolean
  /** Words typed on the page behind and not saved yet, which the text starts with; null: none. */
  readonly startWith: string | null
  readonly note?: string
  /** `live`: the words that went live while it was open; null: none did. */
  readonly onClose: (live: string | null) => void
}

/** The prompt as the opened prompt's screens take it. Its id is the address of the target answered. */
function openedOf(kind: WorkspacePromptKind, prompt: WorkspacePrompt): OpenedPrompt {
  return {
    id: workspacePromptId(kind, prompt.target_id), slug: prompt.target_id, display_name: prompt.name,
    active_version_number: prompt.active_version_number, active_content: prompt.content,
    needs_passing_test: prompt.needs_passing_test, placeholders: null, case_keys: prompt.case_keys,
  }
}

interface OpenedProps {
  readonly prompt: OpenedPrompt
  readonly readOnly: boolean
  readonly startWith: string | null
  readonly onLive: (words: string) => void
}

/** The prompt's two columns: what is edited, or one test run, and beside it the facts and the runs. */
function Opened({ prompt, readOnly, startWith, onLive }: OpenedProps) {
  const [runId, setRunId] = useState<string | null>(null)
  const run = useTestRun(prompt.id, runId)
  const place = useMemo<PromptPlace>(() => ({ openRun: setRunId, onLive }), [onLive])
  return (
    <PromptPlaceProvider value={place}>
      <TabColumns
        {...SECTION_COLUMNS}
        main={<PromptOpenBody prompt={prompt} runId={runId} run={run} readOnly={readOnly} startWith={startWith} />}
        side={<PromptOpenSide prompt={prompt} runId={runId} run={run} readOnly={readOnly} />}
      />
    </PromptPlaceProvider>
  )
}

/** The words in use, under the target asked for; dropped once the dialog is closed (see the head of this file). */
function useWorkspacePrompt(kind: WorkspacePromptKind, target: string) {
  const asked = workspacePromptId(kind, target)
  return useQuery<WorkspacePrompt, ApiHttpError>({
    queryKey: promptKeys.prompt(asked), queryFn: () => getWorkspacePrompt(asked), cacheTime: 0, retry: false,
  })
}

function DialogFrame({ kind, target, readOnly, startWith, note, onClose }: WorkspacePromptDialogProps) {
  const read = useWorkspacePrompt(kind, target)
  const prompt = useMemo(() => (read.data ? openedOf(kind, read.data) : null), [kind, read.data])
  const draft = useDraft()
  const [asking, setAsking] = useState(false)
  const live = useRef<string | null>(null)
  const onLive = useCallback((words: string) => { live.current = words }, [])
  const finish = () => onClose(live.current)
  const leave = () => { if (draft.dirty) setAsking(true); else finish() }
  const saveAndClose = async () => { if (await draft.saveAll()) finish(); else setAsking(false) }
  const name = prompt?.display_name ?? VERSIONS_AND_TESTS
  const question = [unsavedQuestion(name, draft.dirtyLabels), startWith === null ? null : TYPED_BEHIND]
  return (
    <Dialog open onOpenChange={(next) => { if (!next) leave() }}>
      <DialogContent size="xl" data-testid="workspace-prompt-dialog">
        <DialogHeader>
          <DialogTitle className="font-serif text-[22px] font-medium leading-tight">{VERSIONS_AND_TESTS}</DialogTitle>
          <DialogDescription>{prompt ? dialogLine(prompt.display_name, note) : note ?? ''}</DialogDescription>
        </DialogHeader>
        {prompt && <Opened key={prompt.id} prompt={prompt} readOnly={readOnly} startWith={startWith} onLive={onLive} />}
        {!prompt && read.isError && (
          <FailedLine text={refusalSentence(read.error) ?? READ_FAILED} onRetry={() => { void read.refetch() }} testId="workspace-prompt-failed" />
        )}
        {!prompt && !read.isError && <SkeletonCard />}
        <LeaveDialog
          open={asking} title={CLOSE_TITLE} question={question.filter(Boolean).join(' ')} saving={draft.saving}
          testId={CLOSE_DIALOG_TEST_ID} onSave={() => { void saveAndClose() }} onDiscard={finish} onStay={() => setAsking(false)}
        />
      </DialogContent>
    </Dialog>
  )
}

export function WorkspacePromptDialog(props: WorkspacePromptDialogProps) {
  return (
    <DraftProvider areas={PROMPT_AREAS}>
      <DialogFrame {...props} />
    </DraftProvider>
  )
}
