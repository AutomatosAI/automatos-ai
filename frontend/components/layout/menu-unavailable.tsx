'use client'

/**
 * PRD-288 §9.4 — what each menu draws when no menu could be loaded and none is kept on the
 * device: one plain sentence and a button that asks again (lib/menu/store.ts `retryMenu`). Each
 * one is built from the classes its own menu already uses.
 */
import { RotateCw } from 'lucide-react'

import { retryMenu } from '@/lib/menu/store'

export const MENU_UNAVAILABLE = 'The menu could not be loaded.'
export const TRY_AGAIN = 'Try again'

/** Studio's sidebar: the sentence as small quiet text (not the capitals group line), the button as a menu item. */
export function StudioMenuUnavailable({ collapsed }: { readonly collapsed: boolean }) {
  return (
    <div>
      {!collapsed && <div className="px-2 py-1 text-xs text-muted-foreground" role="status">{MENU_UNAVAILABLE}</div>}
      <button
        type="button"
        className="sh-item"
        style={{ width: '100%' }}
        onClick={retryMenu}
        aria-label={TRY_AGAIN}
        title={collapsed ? MENU_UNAVAILABLE : undefined}
      >
        <RotateCw className="sh-ic" strokeWidth={1.6} />
        {!collapsed && <span>{TRY_AGAIN}</span>}
      </button>
    </div>
  )
}

/** The classic rail: the sentence under the rail's padding, the button as a rail item. */
export function RailMenuUnavailable({ collapsed }: { readonly collapsed: boolean }) {
  return (
    <div>
      {!collapsed && <p className="px-3 py-2 text-xs text-muted-foreground" role="status">{MENU_UNAVAILABLE}</p>}
      <button
        type="button"
        onClick={retryMenu}
        className="flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative hover:bg-secondary/40"
        aria-label={TRY_AGAIN}
      >
        <RotateCw className="w-[18px] h-[18px] shrink-0 text-muted-foreground group-hover:text-foreground" />
        {!collapsed && (
          <span className="text-sm font-medium text-muted-foreground group-hover:text-foreground truncate">{TRY_AGAIN}</span>
        )}
        {collapsed && (
          <div className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
            {MENU_UNAVAILABLE}
          </div>
        )}
      </button>
    </div>
  )
}

/** The classic phone menu: the sentence, then the button as a 48-pixel row. */
export function PhoneMenuUnavailable() {
  return (
    <div>
      <p className="px-4 py-3 text-sm text-muted-foreground" role="status">{MENU_UNAVAILABLE}</p>
      <button
        type="button"
        onClick={retryMenu}
        className="flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220 min-h-[48px] hover:bg-secondary/40 active:bg-secondary/60"
      >
        <RotateCw className="w-5 h-5 shrink-0 text-muted-foreground" />
        <span className="text-sm font-medium text-muted-foreground">{TRY_AGAIN}</span>
      </button>
    </div>
  )
}
