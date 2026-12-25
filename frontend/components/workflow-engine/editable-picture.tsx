'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { Pencil } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import type { GivenEdits } from '@/hooks/use-workflows-api'
import { workflowDraftHref } from '@/lib/workflow-links'
import type { Edits } from '@/types/workflows'
import { EditValues } from './edit-values'
import { PictureWithCases, type PictureWithCasesProps } from './what-if'

export interface EditablePictureProps extends Omit<PictureWithCasesProps, 'under' | 'beside'> {
  edits: Edits
  /** The version or the draft that is on the screen, or null when it cannot be changed. */
  from: Omit<GivenEdits, 'edits'> | null
}

/** The picture, with a way to change the values of each step. What comes of it is a draft, which opens at once. */
export function EditablePicture({ edits, from, ...picture }: EditablePictureProps) {
  const router = useRouter()
  const changeable = useCanAct() && from !== null
  const [step, setStep] = useState<string | null>(null)
  // The workflow itself is under an empty name.
  const title = step === '' ? picture.picture.head.title : picture.picture.cards.find((one) => one.id === step)?.title
  return (
    <>
      <PictureWithCases
        {...picture}
        beside={changeable && edits['']?.length > 0 && (
          <Button size="sm" variant="ghost" onClick={() => setStep('')}><Pencil className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />Change its name</Button>
        )}
        under={(one) => changeable && one.state !== 'gone' && edits[one.id]?.length > 0 && (
          <Button size="sm" variant="ghost" className="-mb-1 -ml-2 mt-1 h-7 text-xs text-muted-foreground" onClick={() => setStep(one.id)}>
            <Pencil className="mr-1 h-3 w-3" aria-hidden="true" />Change<span className="sr-only"> “{one.title}”</span>
          </Button>
        )}
      />
      {from && step !== null && title !== undefined && (
        <EditValues
          key={step} title={title} edits={edits[step]} from={from} onClose={() => setStep(null)}
          onMade={(draft) => { setStep(null); router.push(workflowDraftHref(draft.id) as any) }}
        />
      )}
    </>
  )
}
