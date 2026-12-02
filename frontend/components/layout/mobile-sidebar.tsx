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
import { useSystemRole } from '@/contexts/role-context'
import { resolveActiveEntryId } from '@/lib/menu/active'
import { useMenuState } from '@/lib/menu/store'
import type { MenuEntry } from '@/lib/menu/types'
import { classicNavEntries, classicNavLook } from './classic-nav-items'
import { PhoneMenuUnavailable } from './menu-unavailable'

/**
 * The classic phone menu. PRD-288 §9.4: its entries are the menu core serves (lib/menu), in the
 * served order and by their short labels, each with the classic icon and colour it has always had
 * (classic-nav-items.ts); core already applied the edition, role and plan rules. The Docs and
 * Settings links at the foot are the menu's own (Settings for an admin only).
 */

interface MobileSidebarProps {
  onNavigate: () => void
}

interface MobileNavItemProps {
  entry: MenuEntry
  index: number
  isActive: boolean
  /** An admin's own icon for this entry (system_icon_mappings), or null. */
  premiumNavIcon: string | null
  onNavigate: () => void
}

/** One served entry, as a 48-pixel row with its classic icon and colour and its short label. */
function MobileNavItem({ entry, index, isActive, premiumNavIcon, onNavigate }: MobileNavItemProps) {
  const { icon: Icon, iconColor } = classicNavLook(entry)
  return (
    <motion.div
      initial={{ opacity: 0, x: -12 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.03 }}
    >
      <Link
        href={entry.href}
        onClick={onNavigate}
        className={cn(
          'flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220',
          'min-h-[48px]',
          isActive
            ? 'bg-primary/10 border border-primary/20'
            : 'hover:bg-secondary/40 active:bg-secondary/60'
        )}
      >
        {premiumNavIcon ? (
          <PremiumIcon name={premiumNavIcon} size={20} className="shrink-0" />
        ) : (
          <Icon
            className={cn(
              'w-5 h-5 shrink-0',
              isActive ? 'text-primary' : iconColor || 'text-muted-foreground'
            )}
          />
        )}
        <div className="min-w-0">
          <p className={cn(
            'text-sm',
            isActive ? 'font-semibold text-foreground' : 'font-medium text-muted-foreground'
          )}>
            {entry.short_label}
          </p>
          <p className="text-xs text-muted-foreground/70 truncate">{entry.description}</p>
        </div>
      </Link>
    </motion.div>
  )
}

export function MobileSidebar({ onNavigate }: MobileSidebarProps) {
  const pathname = usePathname()
  const { isAdmin } = useSystemRole()
  const { data: iconMappings = {} } = useSystemIcons()
  const { status, menu } = useMenuState()
  const activeId = pathname && menu ? resolveActiveEntryId(menu, pathname) : null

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
        {classicNavEntries(menu).map((entry, index) => (
          <MobileNavItem
            key={entry.id}
            entry={entry}
            index={index}
            isActive={activeId === entry.id}
            premiumNavIcon={entry.icon_key ? iconMappings[entry.icon_key] ?? null : null}
            onNavigate={onNavigate}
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

        {/* Settings — Admin only */}
        {isAdmin && (
          <Link
            href="/settings"
            onClick={onNavigate}
            className={cn(
              'flex items-center gap-3 w-full px-4 py-3 rounded-xl transition-all duration-220 min-h-[48px]',
              pathname === '/settings'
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
        )}
      </div>
    </div>
  )
}
