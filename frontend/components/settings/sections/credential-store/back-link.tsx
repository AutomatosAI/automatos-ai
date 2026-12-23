'use client'

/**
 * PRD-293 US-407 — the link from an opened credential (or the add form) back to the list. Going back is a move
 * within the section, which the frame never asks about, but it unmounts the open credential and its unsaved
 * edits with it: so while something is unsaved, the link asks first (Save, Discard or Stay).
 */
import { useState } from 'react'
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'
import { useRouter } from 'next/navigation'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { LeaveDialog } from '@/components/shared/page/draft/leave-dialog'
import { LEAVE_TITLE, unsavedQuestion } from '@/components/shared/page/page-copy'
import { settingsSectionHref } from '@/lib/settings/sections'
import { cn } from '@/lib/utils'

import { BACK_TO_LIST } from './copy'

const LINK_CLASS = cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground hover:text-muted-foreground', FOCUS_RING)
const LIST_HREF = settingsSectionHref('credentials')

export function BackLink() {
  const draft = useDraft()
  const router = useRouter()
  const [asking, setAsking] = useState(false)
  const content = (<><ArrowLeft className="h-[15px] w-[15px]" aria-hidden="true" />{BACK_TO_LIST}</>)
  if (!draft.dirty) return <Link href={LIST_HREF} className={LINK_CLASS}>{content}</Link>
  const leave = (save: boolean) => async () => {
    if (save && !(await draft.saveAll())) { setAsking(false); return }
    if (!save) draft.discardAll()
    setAsking(false)
    router.push(LIST_HREF)
  }
  return (
    <>
      <button type="button" className={LINK_CLASS} onClick={() => setAsking(true)}>{content}</button>
      <LeaveDialog
        open={asking} title={LEAVE_TITLE} question={unsavedQuestion(BACK_TO_LIST, draft.dirtyLabels)} saving={draft.saving}
        testId="credential-back-dialog" onSave={() => { void leave(true)() }} onDiscard={() => { void leave(false)() }} onStay={() => setAsking(false)}
      />
    </>
  )
}
