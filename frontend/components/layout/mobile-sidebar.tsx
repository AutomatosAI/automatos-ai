'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { motion } from 'framer-motion'
import {
  Settings,
  BookOpen,
  ExternalLink,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { PremiumIcon } from '@/components/shared'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { activeMenuIds } from '@/lib/menu/active'
import { isSettingsPath } from '@/lib/menu/settings-link'
import { SETTINGS_HREF } from '@/lib/settings/sections'
import { useNavMenuState } from './nav-sub-entries/use-nav-menu'
import { classicNavEntries, classicNavLook } from './classic-nav-items'
import { PhoneMenuUnavailable } from './menu-unavailable'
import { CLASSIC_PHONE_SUB_LOOK } from './nav-sub-entries/classic-looks'
import { NO_ACTIVE_IDS, navEntryViews, type NavEntryView } from './nav-sub-entries/model'
import { CurrentSectionNote, SubEntryGroup } from './nav-sub-entries/sub-entry-group'
import { useOpenChoices, type SetGroupOpen } from './nav-sub-entries/use-open-choices'

/**
 * The classic phone menu. PRD-288 §9.4: its entries are the menu core serves (lib/menu), in the
 * served order and by their short labels, each with the classic icon and colour it has always had
 * (classic-nav-items.ts); core already applied the edition, role and plan rules. The Docs and
 * Settings links at the foot are the menu's own; Settings is shown to every member and lit on
 * every section address (PRD-293 §4.4).
 *
 * PRD-291 §4.10: an entry with sub-entries draws them indented under it, in 48-pixel rows, with a
 * 44-pixel chevron that opens or closes the group (as the design's phone menu draws it) and leaves
 * the sheet open. The group opens by itself on one of its pages; its name goes to its first
 * sub-entry.
 */

interface MobileSidebarProps {
  onNavigate: () => void
}

interface MobileNavLinkProps {
  view: NavEntryView
  /** An admin's own icon for this entry (system_icon_mappings), or null. */
  premiumNavIcon: string | null
  onClick: () => void
  /** Drawn beside a chevron: it takes the row's free width. */
  inRow?: boolean
}

/** An entry's 48-pixel row: its classic icon and colour and its short label; the fill when it is the page. */
function MobileNavLink({ view, premiumNavIcon, onClick, inRow = false }: MobileNavLinkProps) {
  const { entry, isPage, holdsPage } = view
  const lit = isPage || holdsPage
  const { icon: Icon, iconColor } = classicNavLook(entry)
  return (
    <Link
      href={view.href}
      onClick={onClick}
      className={cn(
        'flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220',
        'min-h-[48px]',
        isPage
          ? 'bg-primary/10 border border-primary/20'
          : 'hover:bg-secondary/40 active:bg-secondary/60',
        inRow && 'flex-1 min-w-0'
      )}
    >
      {premiumNavIcon ? (
        <PremiumIcon name={premiumNavIcon} size={20} className="shrink-0" />
      ) : (
        <Icon className={cn('w-5 h-5 shrink-0', lit ? 'text-primary' : iconColor || 'text-muted-foreground')} />
      )}
      <div className="min-w-0">
        <p className={cn('text-sm', lit ? 'font-semibold text-foreground' : 'font-medium text-muted-foreground')}>
          {entry.short_label}
        </p>
        <p className="text-xs text-muted-foreground/70 truncate">{entry.description}</p>
      </div>
      <CurrentSectionNote holdsPage={holdsPage} />
    </Link>
  )
}

interface MobileNavItemProps {
  view: NavEntryView
  index: number
  premiumNavIcon: string | null
  onNavigate: () => void
  onOpenChange: SetGroupOpen
}

/** One served entry: its row, and under it its sub-entries when it has some. */
function MobileNavItem({ view, index, premiumNavIcon, onNavigate, onOpenChange }: MobileNavItemProps) {
  const openAndGo = () => {
    onOpenChange(view.entry.id, true)
    onNavigate()
  }
  return (
    <motion.div
      initial={{ opacity: 0, x: -12 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.03 }}
    >
      {view.hasSubEntries ? (
        <SubEntryGroup
          view={view}
          look={CLASSIC_PHONE_SUB_LOOK}
          onOpenChange={onOpenChange}
          onNavigate={onNavigate}
          name={<MobileNavLink view={view} premiumNavIcon={premiumNavIcon} onClick={openAndGo} inRow />}
        />
      ) : (
        <MobileNavLink view={view} premiumNavIcon={premiumNavIcon} onClick={onNavigate} />
      )}
    </motion.div>
  )
}

export function MobileSidebar({ onNavigate }: MobileSidebarProps) {
  const pathname = usePathname()
  const { data: iconMappings = {} } = useSystemIcons()
  const { status, menu } = useNavMenuState()
  const ids = pathname && menu ? activeMenuIds(menu, pathname) : NO_ACTIVE_IDS
  const [choices, setGroupOpen] = useOpenChoices(ids.entryId)

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center gap-3 px-5 py-4 border-b border-border/50">
        <img
          src="/brand/automatos-mark-hi.png"
          alt="Automatos"
          className="h-8 w-auto opacity-95"
          draggable={false}
        />
        <span className="text-lg font-semibold tracking-wide text-foreground">
          AUTOMATOS A.I.
        </span>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-3 py-3 space-y-1">
        {navEntryViews(classicNavEntries(menu), ids, choices).map((view, index) => (
          <MobileNavItem
            key={view.entry.id}
            view={view}
            index={index}
            premiumNavIcon={view.entry.icon_key ? iconMappings[view.entry.icon_key] ?? null : null}
            onNavigate={onNavigate}
            onOpenChange={setGroupOpen}
          />
        ))}
        {status === 'failed' && <PhoneMenuUnavailable />}
      </nav>

      {/* Docs + Settings at bottom */}
      <div className="border-t border-border/50 px-3 py-3 space-y-1">
        {/* Documentation link */}
        <a
          href="https://docs.automatos.app"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220 min-h-[48px] hover:bg-secondary/40 active:bg-secondary/60"
        >
          <BookOpen className="w-5 h-5 shrink-0 text-muted-foreground" />
          <p className="text-sm font-medium text-muted-foreground">Docs</p>
          <ExternalLink className="w-3 h-3 text-muted-foreground/50 ml-auto" />
        </a>

        {/* Settings — every member (PRD-293 §4.4) */}
        <Link
          href={SETTINGS_HREF}
          onClick={onNavigate}
          className={cn(
            'flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220 min-h-[48px]',
            isSettingsPath(pathname)
              ? 'bg-primary/10 border border-primary/20'
              : 'hover:bg-secondary/40 active:bg-secondary/60'
          )}
        >
          {iconMappings['nav_settings'] ? (
            <PremiumIcon name={iconMappings['nav_settings']} size={20} className="shrink-0" />
          ) : (
            <Settings className="w-5 h-5 shrink-0 text-muted-foreground" />
          )}
          <p className="text-sm font-medium text-muted-foreground">Settings</p>
        </Link>
      </div>
    </div>
  )
}
