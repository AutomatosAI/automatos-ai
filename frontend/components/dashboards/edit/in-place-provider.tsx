'use client'

/**
 * PRD-300 D24 (editing in place) — puts the dashboard under it in edit mode: the editor's state for the frames
 * (./in-place-context.tsx), and the drawing the parts ask for (components/dashboards/tiles/part-editing.tsx): each
 * part in its frame (./part-frame.tsx), each title one that changes when clicked (./inline-title.tsx).
 */
import type { ReactNode } from 'react'

import { PartEditingContext, type PartEditing, type TitleSlot } from '@/components/dashboards/tiles/part-editing'

import { InPlaceContext, type InPlace } from './in-place-context'
import { InlineTitle } from './inline-title'
import { PartFrame } from './part-frame'

function framed(id: string, part: ReactNode): ReactNode {
  return <PartFrame id={id}>{part}</PartFrame>
}

function titled(slot: TitleSlot): ReactNode {
  return <InlineTitle {...slot} />
}

const IN_PLACE: PartEditing = Object.freeze({ frame: framed, title: titled })

export function InPlaceProvider({ value, children }: { value: InPlace; children: ReactNode }) {
  return (
    <InPlaceContext.Provider value={value}>
      <PartEditingContext.Provider value={IN_PLACE}>{children}</PartEditingContext.Provider>
    </InPlaceContext.Provider>
  )
}
