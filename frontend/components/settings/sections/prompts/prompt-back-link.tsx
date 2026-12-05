'use client'

/**
 * PRD-294 §4.8 — the link from an opened prompt back to the list. Going back is a move within the section, which
 * the frame never asks about, but it unmounts the prompt and its unsaved text with it: so while the text is
 * unsaved, the link asks first (Save, Discard or Stay), as the section frame does on leaving.
 */
import { useState } from 'react'
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'
import { useRouter } from 'next/navigation'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { LeaveDialog } from '@/components/shared/page/draft/leave-dialog'
import { LEAVE_TITLE, unsavedQuestion } from '@/components/shared/page/page-copy'
import { cn } from '@/lib/utils'

import { BACK_TO_LIST } from './copy'
import { promptsHref } from './prompt-model'

const LINK_CLASS = cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)

export function PromptBackLink() {
  const draft = useDraft()
  const router = useRouter()
  const [asking, setAsking] = useState(false)
  const content = (<><ArrowLeft className="h-[15px] w-[15px]" aria-hidden="true" />{BACK_TO_LIST}</>)
  if (!draft.dirty) return <Link href={promptsHref()} className={LINK_CLASS}>{content}</Link>
  const leave = async (save: boolean) => {
    if (save && !(await draft.saveAll())) { setAsking(false); return }
    if (!save) draft.discardAll()
    setAsking(false)
    router.push(promptsHref())
  }
  return (
    <>
      <button type="button" className={LINK_CLASS} onClick={() => setAsking(true)}>{content}</button>
      <LeaveDialog
        open={asking} title={LEAVE_TITLE} question={unsavedQuestion(BACK_TO_LIST, draft.dirtyLabels)} saving={draft.saving}
        testId="prompt-back-dialog" onSave={() => { void leave(true) }} onDiscard={() => { void leave(false) }}
        onStay={() => setAsking(false)}
      />
    </>
  )
}
