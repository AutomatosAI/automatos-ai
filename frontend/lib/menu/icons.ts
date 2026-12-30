/**
 * PRD-288 §9.4 — the served `icon` names, mapped to the lucide icons Studio's sidebar draws.
 * The names are lucide's own (kebab case). A name this map does not know, such as a module's
 * own, draws `Box`.
 */
import type { LucideIcon } from 'lucide-react'
import {
  BookOpen,
  Bot,
  Box,
  Building2,
  ClipboardList,
  Gauge,
  GitPullRequest,
  Hash,
  LayoutDashboard,
  Library,
  MessagesSquare,
  Package,
  PlugZap,
  Settings,
  Store,
  TrendingUp,
  Users,
} from 'lucide-react'

export const DEFAULT_MENU_ICON: LucideIcon = Box

const MENU_ICONS: Readonly<Record<string, LucideIcon>> = Object.freeze({
  'messages-square': MessagesSquare,
  hash: Hash,
  'layout-dashboard': LayoutDashboard,
  gauge: Gauge,
  'git-pull-request': GitPullRequest,
  'clipboard-list': ClipboardList,
  package: Package,
  bot: Bot,
  'plug-zap': PlugZap,
  library: Library,
  store: Store,
  users: Users,
  'trending-up': TrendingUp,
  'building-2': Building2,
  'book-open': BookOpen,
  settings: Settings,
  box: Box,
})

/** The icon for a served icon name; `Box` for a name this map does not know. */
export function menuIcon(name: string): LucideIcon {
  return Object.prototype.hasOwnProperty.call(MENU_ICONS, name) ? MENU_ICONS[name] : DEFAULT_MENU_ICON
}
