'use client'

/**
 * PRD-293 §4.5, §4.10 — one open section: its head (the group as an eyebrow, the name, its one line, at most one
 * action), then its body. A section draws its own cards "For the whole install" (§4.9) inside its body.
 *
 * A section the person may only read (D29) shows the read-only line first, and its body sits in a disabled
 * fieldset: every native control and every button inside it (switches, selects and menus are buttons) is disabled
 * by the browser, so nothing in today's tab can be used, while everything it shows stays in sight. A menu or a
 * select opens on a pointer press, which a disabled control still receives, and draws its list outside the
 * fieldset; the fieldset stops that press, so no such list opens.
 *
 * The Advanced card sits outside the fieldset: what the operator may do follows from being the operator, not from
 * the role in the open workspace (§4.1). On mount, a hash in the address is scrolled to (./use-scroll-to-hash.ts).
 */
import type { PointerEvent, ReactNode } from 'react'

import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import { SectionHead } from '@/components/shared/page/section-head'
import type { SettingsAccess, SettingsSection } from '@/lib/settings/sections'

import { useScrollToHash } from './use-scroll-to-hash'

/** What a pointer press can open: a control, or what a menu or a select draws as its trigger. */
const PRESSABLE = 'button, input, select, textarea, [role="combobox"]'

/** In a disabled fieldset, a press on a control reaches nothing inside it. */
function stopPressOnControl(event: PointerEvent<HTMLFieldSetElement>): void {
  const target = event.target instanceof Element ? event.target : null
  if (target?.closest(PRESSABLE)) event.stopPropagation()
}

export function ReadOnlyGate({ readOnly, children }: { readonly readOnly: boolean; readonly children: ReactNode }) {
  if (!readOnly) return <>{children}</>
  return (
    <>
      <ReadOnlyLine />
      <fieldset
        disabled
        onPointerDownCapture={stopPressOnControl}
        className="m-0 mt-6 min-w-0 border-0 p-0"
        data-testid="settings-read-only"
      >
        {children}
      </fieldset>
    </>
  )
}

export interface SectionViewProps {
  readonly section: SettingsSection
  readonly groupLabel: string
  readonly access: SettingsAccess
  /** A section rebuilt on the Settings parts draws its own read-only rows; the shell only says so above it. */
  readonly rebuilt?: boolean
  /** The section's one action, at the right of its head. */
  readonly action?: ReactNode
  /** The section's folded "Advanced" card (./advanced/advanced-card.tsx), drawn last and never read-only. */
  readonly advanced?: ReactNode
  readonly children: ReactNode
}

const HEAD_PADDING = 'px-4 pb-6 pt-4 md:px-8 md:pt-7'

export function SectionView({ section, groupLabel, access, rebuilt = false, action, advanced, children }: SectionViewProps) {
  useScrollToHash()
  const readOnly = access === 'read'
  return (
    <section aria-label={section.label} data-testid="settings-section" data-section={section.id}>
      <SectionHead
        eyebrow={groupLabel} title={section.label} lede={section.line} action={action}
        className={HEAD_PADDING} testId="settings-section-head"
      />
      <div className="space-y-6 px-4 pb-16 md:px-8">
        <div>
          {rebuilt ? (
            <>
              {readOnly && <ReadOnlyLine className="mb-6" />}
              {children}
            </>
          ) : (
            <ReadOnlyGate readOnly={readOnly}>{children}</ReadOnlyGate>
          )}
        </div>
        {advanced}
      </div>
    </section>
  )
}
