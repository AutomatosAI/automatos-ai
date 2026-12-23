'use client'

/**
 * PRD-293 US-403, US-406 — one installed theme in a list card (the list shape, §4.5): a tile with its initial, its
 * name and version, its theme id small in mono, its marks, the reason it was revoked when it was, and the row's
 * actions on the right. Theme and Themes give it different actions; the name and every reason are the server's.
 */
import type { ReactNode } from 'react'
import { Lock } from 'lucide-react'

import type { InstalledTheme } from '@/lib/api-client'
import { themeName } from '@/components/settings/themes/theme-labels'
import { ThemeMarks } from './theme-marks'

/** The list inside a card: items parted by hairlines, as a card's rows are. */
export const ITEM_LIST_CLASS = 'm-0 flex list-none flex-col divide-y divide-border/60 p-0'

function initialOf(name: string): string {
  return name.trim().charAt(0).toUpperCase()
}

export interface ThemeItemProps {
  readonly install: InstalledTheme
  /** The row's controls, or a word; nothing for a reader. */
  readonly actions?: ReactNode
}

export function ThemeItem({ install, actions }: ThemeItemProps) {
  const name = themeName(install)
  return (
    <li className="flex flex-wrap items-start gap-x-3.5 gap-y-3 py-4" data-testid={`installed-theme-${install.installId}`}>
      <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-sm font-semibold text-foreground">
        {initialOf(name)}
      </span>
      <div className="flex min-w-[12rem] flex-1 flex-col gap-1">
        <span className="text-sm font-medium text-foreground">
          {name} <span className="text-xs font-normal text-muted-foreground">{install.version}</span>
        </span>
        <span className="truncate font-mono text-[11px] leading-snug text-muted-foreground">{install.themeId}</span>
        <ThemeMarks install={install} />
        {install.revoked && <p className="m-0 text-[12.5px] leading-normal text-destructive">{install.revoked.reason}</p>}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </li>
  )
}

/** A sentence saying who can do what this person cannot, under a card's rows (§4.10). */
export function LockedLine({ children, testId }: { readonly children: ReactNode; readonly testId?: string }) {
  return (
    <p data-testid={testId} className="m-0 inline-flex items-center gap-1.5 py-3 text-[12.5px] font-medium leading-normal text-foreground">
      <Lock className="h-[13px] w-[13px] shrink-0 text-muted-foreground" aria-hidden="true" />
      {children}
    </p>
  )
}
