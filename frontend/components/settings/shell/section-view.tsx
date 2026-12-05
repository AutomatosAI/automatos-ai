'use client'

/**
 * PRD-293 §4.5, §4.10 — one open section: its head (the group as an eyebrow, the name, its one line), then its body.
 *
 * A section the person may only read (D29) shows the read-only line first, and its body sits in a disabled
 * fieldset: every native control and every button inside it (switches, selects and menus are buttons) is disabled
 * by the browser, so nothing in today's tab can be used, while everything it shows stays in sight.
 */
import type { ReactNode } from 'react'

import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import type { SettingsAccess, SettingsSection } from '@/lib/settings/sections'

export function ReadOnlyGate({ readOnly, children }: { readonly readOnly: boolean; readonly children: ReactNode }) {
  if (!readOnly) return <>{children}</>
  return (
    <>
      <ReadOnlyLine />
      <fieldset disabled className="m-0 mt-6 min-w-0 border-0 p-0" data-testid="settings-read-only">
        {children}
      </fieldset>
    </>
  )
}

export function SectionHead({ section, groupLabel }: { readonly section: SettingsSection; readonly groupLabel: string }) {
  return (
    <header className="flex flex-col gap-1.5 px-4 pb-6 pt-4 md:px-8 md:pt-7" data-testid="settings-section-head">
      <p className="m-0 hidden font-mono text-[10.5px] font-semibold uppercase tracking-[0.1em] text-muted-foreground md:block">
        {groupLabel}
      </p>
      <h1 className="m-0 font-serif text-[26px] font-medium leading-tight text-foreground md:text-[28px]">{section.label}</h1>
      <p className="m-0 max-w-[68ch] text-sm leading-normal text-muted-foreground">{section.line}</p>
    </header>
  )
}

export interface SectionViewProps {
  readonly section: SettingsSection
  readonly groupLabel: string
  readonly access: SettingsAccess
  readonly children: ReactNode
}

export function SectionView({ section, groupLabel, access, children }: SectionViewProps) {
  return (
    <section aria-label={section.label} data-testid="settings-section" data-section={section.id}>
      <SectionHead section={section} groupLabel={groupLabel} />
      <div className="px-4 pb-16 md:px-8">
        <ReadOnlyGate readOnly={access === 'read'}>{children}</ReadOnlyGate>
      </div>
    </section>
  )
}
