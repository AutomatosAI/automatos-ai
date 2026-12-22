
'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { motion } from 'framer-motion'
import {
  Settings,
  ChevronLeft,
  MessageCircle,
  PanelLeft,
  BookOpen,
  ExternalLink,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { PremiumIcon } from '@/components/shared'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { activeMenuIds } from '@/lib/menu/active'
import { SETTINGS_LINK_DESCRIPTION, isSettingsPath } from '@/lib/menu/settings-link'
import { SETTINGS_HREF } from '@/lib/settings/sections'
import { useNavMenuState } from './nav-sub-entries/use-nav-menu'
import type { MenuEntry } from '@/lib/menu/types'
import { classicNavEntries, classicNavLook } from './classic-nav-items'
import { RailMenuUnavailable } from './menu-unavailable'
import { CLASSIC_RAIL_SUB_LOOK } from './nav-sub-entries/classic-looks'
import { NO_ACTIVE_IDS, navEntryViews, type NavEntryView } from './nav-sub-entries/model'
import { RailSubMenu } from './nav-sub-entries/rail-sub-menu'
import { CurrentSectionNote, SubEntryGroup } from './nav-sub-entries/sub-entry-group'
import { useOpenChoices, type SetGroupOpen } from './nav-sub-entries/use-open-choices'

/**
 * The classic rail. PRD-288 §9.4: its entries are the menu core serves (lib/menu), in the served
 * order, each with the classic icon and colour it has always had (classic-nav-items.ts); core
 * already applied the edition, role and plan rules. The Chat History button and the Docs and
 * Settings links at the foot are the rail's own.
 *
 * PRD-291 §4.10: an entry with sub-entries draws them (nav-sub-entries/). Expanded, they are
 * indented under it, with a chevron that opens or closes the group without folding the rail; a
 * link that goes somewhere still folds it. Folded to icons (the default), its icon opens the same
 * small menu of them beside the rail as Studio's rail does, since the pages drop their own tab rows
 * wherever this chrome is drawn.
 */

interface SidebarProps {
  collapsed: boolean
  onToggle: (collapsed: boolean) => void
}

/** The icon names an admin chose (system_icon_mappings), keyed by icon_key. */
type IconMappings = Record<string, string | undefined>

/** Chat-only: toggles the chat history panel. */
function ChatHistoryToggle({ collapsed }: { collapsed: boolean }) {
  return (
    <motion.div
      key="chat-history-toggle"
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.05 }}
    >
      <button
        type="button"
        onClick={() => {
          if (typeof window !== 'undefined') {
            window.dispatchEvent(new CustomEvent('automatos:chat-history-toggle'))
          }
        }}
        className={cn(
          'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
          'hover:bg-secondary/40'
        )}
        aria-label="Toggle chat history"
      >
        <PanelLeft className={cn('w-[18px] h-[18px] shrink-0 transition-colors', collapsed ? 'text-primary/70' : 'text-primary')} />

        {!collapsed && (
          <span className="text-sm font-medium truncate">Chat History</span>
        )}

        {collapsed && (
          <div className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
            Chat History
          </div>
        )}
      </button>
    </motion.div>
  )
}

/** A rail row's classes: the fill when `filled`, the hover otherwise. */
function railRowClass(filled: boolean): string {
  return cn(
    'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
    filled ? 'bg-primary/10 border border-primary/20' : 'hover:bg-secondary/40'
  )
}

/** Finds a folded rail's hover label (it carries `data-folded-label`). */
export const FOLDED_LABEL_SELECTOR = '[data-folded-label]'

/**
 * The label shown beside a folded rail's icon on hover. A `span`, so it is valid inside the button that opens an
 * entry's small menu of sub-entries (an absolutely placed box is drawn as a block either way).
 */
function FoldedLabel({ text }: { text: string }) {
  return (
    <span data-folded-label="" className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
      {text}
    </span>
  )
}

interface ClassicEntryIconProps {
  entry: MenuEntry
  /** The entry is, or holds, the page. */
  lit: boolean
  premiumNavIcon: string | null
}

/** An entry's classic icon and colour, or an admin's own icon. */
function ClassicEntryIcon({ entry, lit, premiumNavIcon }: ClassicEntryIconProps) {
  if (premiumNavIcon) return <PremiumIcon name={premiumNavIcon} size={18} className="shrink-0" />
  const { icon: Icon, iconColor } = classicNavLook(entry)
  return (
    <Icon
      className={cn(
        'w-[18px] h-[18px] shrink-0 transition-colors',
        lit ? 'text-primary' : iconColor || 'text-muted-foreground group-hover:text-foreground'
      )}
    />
  )
}

interface ClassicRailLinkProps {
  view: NavEntryView
  collapsed: boolean
  premiumNavIcon: string | null
  onClick: () => void
  /** Drawn beside a chevron: it takes the row's free width. */
  inRow?: boolean
}

/**
 * An entry's link: the whole entry, or the name of one with sub-entries. The entry that is the
 * page has the fill; one that holds the page keeps its emphasis and says so to a screen reader.
 */
function ClassicRailLink({ view, collapsed, premiumNavIcon, onClick, inRow = false }: ClassicRailLinkProps) {
  const { entry, isPage, holdsPage } = view
  const lit = isPage || holdsPage
  return (
    <Link href={view.href} onClick={onClick} className={cn(railRowClass(isPage), inRow && 'flex-1 min-w-0')}>
      <ClassicEntryIcon entry={entry} lit={lit} premiumNavIcon={premiumNavIcon} />
      {!collapsed && (
        <div className="min-w-0">
          <p className={cn(
            'text-sm truncate',
            lit ? 'font-semibold text-foreground' : 'font-medium text-muted-foreground group-hover:text-foreground'
          )}>
            {entry.label}
          </p>
          <p className="text-xs text-muted-foreground truncate">{entry.description}</p>
        </div>
      )}
      <CurrentSectionNote holdsPage={holdsPage} />
      {collapsed && <FoldedLabel text={entry.label} />}
    </Link>
  )
}

interface ClassicRailItemProps {
  view: NavEntryView
  index: number
  collapsed: boolean
  /** An admin's own icon for this entry (system_icon_mappings), or null. */
  premiumNavIcon: string | null
  onToggle: (collapsed: boolean) => void
  onOpenChange: SetGroupOpen
}

/** What one entry draws: a link, a group with its sub-entries, or (folded) an icon opening their menu. */
function ClassicRailEntry({ view, collapsed, premiumNavIcon, onToggle, onOpenChange }: Omit<ClassicRailItemProps, 'index'>) {
  const fold = () => onToggle(true)
  if (!view.hasSubEntries) {
    return <ClassicRailLink view={view} collapsed={collapsed} premiumNavIcon={premiumNavIcon} onClick={fold} />
  }
  if (collapsed) {
    const lit = view.isPage || view.holdsPage
    return (
      <RailSubMenu
        view={view}
        triggerClassName={railRowClass(lit)}
        icon={<ClassicEntryIcon entry={view.entry} lit={lit} premiumNavIcon={premiumNavIcon} />}
        extra={<FoldedLabel text={view.entry.label} />}
      />
    )
  }
  const openAndFold = () => {
    onOpenChange(view.entry.id, true)
    fold()
  }
  return (
    <SubEntryGroup
      view={view}
      look={CLASSIC_RAIL_SUB_LOOK}
      onOpenChange={onOpenChange}
      onNavigate={fold}
      name={<ClassicRailLink view={view} collapsed={false} premiumNavIcon={premiumNavIcon} onClick={openAndFold} inRow />}
    />
  )
}

/** One served entry on the rail, with its classic icon and colour. */
function ClassicRailItem({ index, ...rest }: ClassicRailItemProps) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.05 }}
    >
      <ClassicRailEntry {...rest} />
    </motion.div>
  )
}

interface ClassicRailFooterProps {
  collapsed: boolean
  pathname: string | null
  iconMappings: IconMappings
}

/** Docs + Settings at the bottom: the rail's own links, shown to everyone; Settings is lit on every section. */
function ClassicRailFooter({ collapsed, pathname, iconMappings }: ClassicRailFooterProps) {
  return (
    <div className="shrink-0 px-3 py-3 border-t border-border/50 space-y-0.5">
      {/* Documentation link */}
      <a
        href="https://docs.automatos.app"
        target="_blank"
        rel="noopener noreferrer"
        className={cn(
          'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
          'hover:bg-secondary/40'
        )}
      >
        <BookOpen className="w-[18px] h-[18px] shrink-0 text-muted-foreground group-hover:text-foreground" />

        {!collapsed && (
          <div className="min-w-0 flex items-center gap-2">
            <p className="text-sm font-medium text-muted-foreground group-hover:text-foreground truncate">Docs</p>
            <ExternalLink className="w-3 h-3 text-muted-foreground/50 shrink-0" />
          </div>
        )}

        {collapsed && (
          <div className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
            Documentation
          </div>
        )}
      </a>

      {/* Settings */}
      <Link
        href={SETTINGS_HREF}
        className={cn(
          'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
          isSettingsPath(pathname)
            ? 'bg-primary/10 border border-primary/20'
            : 'hover:bg-secondary/40'
        )}
      >
        {iconMappings['nav_settings'] ? (
          <PremiumIcon name={iconMappings['nav_settings']} size={18} className="shrink-0" />
        ) : (
          <Settings className="w-[18px] h-[18px] shrink-0 text-muted-foreground group-hover:text-foreground" />
        )}

        {!collapsed && (
          <div className="min-w-0">
            <p className="text-sm font-medium text-muted-foreground group-hover:text-foreground truncate">Settings</p>
            <p className="text-xs text-muted-foreground truncate">{SETTINGS_LINK_DESCRIPTION}</p>
          </div>
        )}

        {collapsed && (
          <div className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
            Settings
          </div>
        )}
      </Link>
    </div>
  )
}

export function Sidebar({ collapsed, onToggle }: SidebarProps) {
  const pathname = usePathname()
  const isChatPage = pathname?.startsWith('/chat') ?? false
  const { data: iconMappings = {} } = useSystemIcons()
  const { status, menu } = useNavMenuState()
  const ids = pathname && menu ? activeMenuIds(menu, pathname) : NO_ACTIVE_IDS
  const [choices, setGroupOpen] = useOpenChoices(ids.entryId)

  return (
    <motion.div
      className={cn(
        'fixed left-0 top-0 z-40 h-screen flex flex-col glass-card border-r border-primary/15 bg-background/25 backdrop-blur-xl shadow-[0_0_80px_hsla(var(--primary)/0.06)] transition-all duration-300',
        collapsed ? 'w-16' : 'w-64'
      )}
      initial={false}
      animate={{ width: collapsed ? 64 : 256 }}
    >
      {/* Header */}
      <div className="shrink-0 flex items-center justify-between p-4 border-b border-border/50">
        {/* Keep header minimal (branding is in top banner/header) */}
        {!collapsed && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="flex items-center"
          >
            <div className="w-8 h-8 rounded-xl bg-secondary/30 border border-primary/15 flex items-center justify-center shadow-[0_0_18px_hsla(var(--primary)/0.10)]">
              <MessageCircle className="w-5 h-5 text-primary" />
            </div>
          </motion.div>
        )}

        <button aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          onClick={() => onToggle(!collapsed)}
          className="p-1 rounded-full hover:bg-secondary/50 transition-colors"
        >
          <ChevronLeft
            className={cn(
              'w-5 h-5 transition-transform duration-300',
              collapsed && 'rotate-180'
            )}
          aria-hidden="true" />
        </button>
      </div>

      {/* Navigation */}
      <nav
        className={cn(
          'flex-1 min-h-0 px-3 py-3 space-y-0.5',
          collapsed ? 'overflow-visible' : 'overflow-y-auto'
        )}
      >
        {isChatPage && <ChatHistoryToggle collapsed={collapsed} />}

        {navEntryViews(classicNavEntries(menu), ids, choices).map((view, index) => (
          <ClassicRailItem
            key={view.entry.id}
            view={view}
            index={index}
            collapsed={collapsed}
            premiumNavIcon={view.entry.icon_key ? iconMappings[view.entry.icon_key] ?? null : null}
            onToggle={onToggle}
            onOpenChange={setGroupOpen}
          />
        ))}

        {status === 'failed' && <RailMenuUnavailable collapsed={collapsed} />}
      </nav>

      <ClassicRailFooter collapsed={collapsed} pathname={pathname} iconMappings={iconMappings} />
    </motion.div>
  )
}
