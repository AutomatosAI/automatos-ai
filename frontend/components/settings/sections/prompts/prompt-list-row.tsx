'use client'

/**
 * PRD-294 §4.8 — one row of the prompts list: the name (a link that opens it in place, `?prompt=<slug>`), what it
 * does, its live version, a mark when a draft exists, and the last test's result on that draft. The list's answer
 * does not carry the draft's test, so a row with a draft reads that prompt's versions (only such rows do).
 */
import Link from 'next/link'

import { FOCUS_RING, StateChip } from '@/components/settings/parts/chips'
import type { StoredPrompt } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import { NO_TEST_FOR_DRAFT, draftMark, liveWords, metaLine, runResultWords } from './copy'
import { promptsHref } from './prompt-model'
import { usePromptVersions } from './prompt-queries'

function DraftTestWord({ prompt }: { readonly prompt: StoredPrompt }) {
  const versions = usePromptVersions(prompt.id)
  const draft = versions.data?.find((version) => version.version_number === prompt.draft_version_number)
  if (!draft) return null
  const words = draft.latest_run ? runResultWords(draft.latest_run) : NO_TEST_FOR_DRAFT
  return <span className="text-[12.5px] text-muted-foreground" data-testid="prompt-draft-test">{words}</span>
}

export function PromptListRow({ prompt }: { readonly prompt: StoredPrompt }) {
  const draftNumber = prompt.draft_version_number
  return (
    <li className="flex min-h-[64px] flex-wrap items-center gap-3.5 py-3" data-testid={`prompt-${prompt.slug}`}>
      <div className="flex min-w-[12rem] flex-1 flex-col gap-0.5">
        <div className="flex flex-wrap items-center gap-2">
          <Link href={promptsHref(prompt.slug)} className={cn('w-fit rounded-sm text-sm font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)}>
            {prompt.display_name}
          </Link>
          {draftNumber !== null && <StateChip tone="warning" testId="prompt-draft-mark">{draftMark(draftNumber)}</StateChip>}
        </div>
        <span className="break-words text-[12.5px] text-muted-foreground">{prompt.description || prompt.slug}</span>
        <span className="text-[12px] text-muted-foreground" data-testid="prompt-meta">{metaLine(prompt.category, prompt.version_count)}</span>
      </div>
      <div className="flex flex-col items-end gap-0.5 text-right">
        <span className="text-[13px] font-medium text-foreground" data-testid="prompt-live">{liveWords(prompt.active_version_number)}</span>
        {draftNumber !== null && <DraftTestWord prompt={prompt} />}
      </div>
    </li>
  )
}
