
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
import { resolveActiveEntryId } from '@/lib/menu/active'
import { useMenuState } from '@/lib/menu/store'
import type { MenuEntry } from '@/lib/menu/types'
import { classicNavEntries, classicNavLook } from './classic-nav-items'
import { RailMenuUnavailable } from './menu-unavailable'

/**
 * The classic rail. PRD-288 §9.4: its entries are the menu core serves (lib/menu), in the served
 * order, each with the classic icon and colour it has always had (classic-nav-items.ts); core
 * already applied the edition, role and plan rules. The Chat History button and the Docs and
 * Settings links at the foot are the rail's own.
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

interface ClassicRailItemProps {
  entry: MenuEntry
  index: number
  collapsed: boolean
  isActive: boolean
  /** An admin's own icon for this entry (system_icon_mappings), or null. */
  premiumNavIcon: string | null
  onToggle: (collapsed: boolean) => void
}

/** One served entry on the rail, with its classic icon and colour. */
function ClassicRailItem({ entry, index, collapsed, isActive, premiumNavIcon, onToggle }: ClassicRailItemProps) {
  const { icon: Icon, iconColor } = classicNavLook(entry)
  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.05 }}
    >
      <Link
        href={entry.href}
        onClick={() => onToggle(true)}
        className={cn(
          'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
          isActive
            ? 'bg-primary/10 border border-primary/20'
            : 'hover:bg-secondary/40'
        )}
      >
        {premiumNavIcon ? (
          <PremiumIcon name={premiumNavIcon} size={18} className="shrink-0" />
        ) : (
          <Icon
            className={cn(
              'w-[18px] h-[18px] shrink-0 transition-colors',
              isActive ? 'text-primary' : iconColor || 'text-muted-foreground group-hover:text-foreground'
            )}
          />
        )}

        {!collapsed && (
          <div className="min-w-0">
            <p className={cn(
              'text-sm truncate',
              isActive ? 'font-semibold text-foreground' : 'font-medium text-muted-foreground group-hover:text-foreground'
            )}>
              {entry.label}
            </p>
            <p className="text-xs text-muted-foreground truncate">{entry.description}</p>
          </div>
        )}

        {/* Tooltip for collapsed state */}
        {collapsed && (
          <div className="absolute left-full ml-2 px-2 py-1 bg-popover/90 border border-border/50 rounded-xl backdrop-blur-lg text-sm whitespace-nowrap opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none z-50">
            {entry.label}
          </div>
        )}
      </Link>
    </motion.div>
  )
}

interface ClassicRailFooterProps {
  collapsed: boolean
  pathname: string | null
  iconMappings: IconMappings
}

/** Docs + Settings at the bottom: the rail's own links, shown to everyone. */
function ClassicRailFooter({ collapsed, pathname, iconMappings }: ClassicRailFooterProps) {
  return (
    <div className="absolute bottom-4 left-3 right-3 space-y-0.5">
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
        href="/settings"
        className={cn(
          'flex items-center gap-3 w-full px-3 py-2 rounded-xl transition-all duration-220 group relative',
          pathname === '/settings'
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
            <p className="text-xs text-muted-foreground truncate">Profile, API keys, preferences</p>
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
  const { status, menu } = useMenuState()
  const activeId = pathname && menu ? resolveActiveEntryId(menu, pathname) : null

  return (
    <motion.div
      className={cn(
        'fixed left-0 top-0 z-40 h-screen glass-card border-r border-primary/15 bg-background/25 backdrop-blur-xl shadow-[0_0_80px_hsla(var(--primary)/0.06)] transition-all duration-300',
        collapsed ? 'w-16' : 'w-64'
      )}
      initial={false}
      animate={{ width: collapsed ? 64 : 256 }}
    >
      {/* Header */}
      <div className="flex items-center justify-between p-4 border-b border-border/50">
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

        <button
          onClick={() => onToggle(!collapsed)}
          className="p-1 rounded-full hover:bg-secondary/50 transition-colors"
        >
          <ChevronLeft
            className={cn(
              'w-5 h-5 transition-transform duration-300',
              collapsed && 'rotate-180'
            )}
          />
        </button>
      </div>

      {/* Navigation */}
      <nav className="px-3 py-3 space-y-0.5">
        {isChatPage && <ChatHistoryToggle collapsed={collapsed} />}

        {classicNavEntries(menu).map((entry, index) => (
          <ClassicRailItem
            key={entry.id}
            entry={entry}
            index={index}
            collapsed={collapsed}
            isActive={activeId === entry.id}
            premiumNavIcon={entry.icon_key ? iconMappings[entry.icon_key] ?? null : null}
            onToggle={onToggle}
          />
        ))}

        {status === 'failed' && <RailMenuUnavailable collapsed={collapsed} />}
      </nav>

      <ClassicRailFooter collapsed={collapsed} pathname={pathname} iconMappings={iconMappings} />
    </motion.div>
  )
}
