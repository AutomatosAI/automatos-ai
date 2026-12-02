/**
 * Studio sidebar menu — single source of truth.
 *
 * Locked from the round-3 shell delivery (`DUMPING AREA/sidebar-header-shell/
 * menu.jsx`). 12 primary items in 3 groups + 2 footer items. British spelling.
 * Routes match the live Next app routes. Lucide icon names.
 *
 * PRD-289 Wave 1 (US-108): Rooms sits beside Chat, its label ROOMS_LABEL (the name is still open, D13), shown only
 * where the install has rooms switched on (`requiredFeature: 'rooms'`, lib/nav-features.ts).
 *
 * PRD §1 / shell rollout reference.
 */

import type { LucideIcon } from 'lucide-react';
import {
  MessagesSquare,
  Hash,
  LayoutDashboard,
  ClipboardList,
  Package,
  Bot,
  PlugZap,
  Library,
  Store,
  Users,
  TrendingUp,
  Building2,
  BookOpen,
  Settings,
} from 'lucide-react';
import type { NavFeature } from '@/lib/nav-features';
import { ROOMS_HREF, ROOMS_LABEL } from '@/lib/rooms/constants';

export type StudioMenuGroup = 'OPERATIONS' | 'WORKFORCE' | 'WORKSPACE';

export interface StudioMenuItem {
  /** Stable id for active-state matching */
  id: string;
  /** Visible label */
  label: string;
  /** One-line description (shown in icon-rail tooltip, optionally below the label) */
  desc: string;
  /** Next route */
  href: string;
  /** Lucide icon */
  icon: LucideIcon;
  /** Group bucket */
  group: StudioMenuGroup;
  /**
   * PRD-222 W2·S1b (US-024): plan-tier exposure key gating this item (an
   * exposure.nav key). Absent ⇒ always shown. A gated item is hidden from the
   * rail when the tier disables it, but its route still resolves (D5).
   */
  requiredExposure?: 'analytics' | 'team';
  /**
   * PRD-244 W0: system-role gate, the same one the classic rail applies
   * (`components/layout/sidebar.tsx`). Absent ⇒ every member sees it.
   */
  requiredRole?: 'admin';
  /**
   * PRD-289: an install switch the server reports on GET /api/workspaces/current (lib/nav-features.ts). Absent ⇒
   * always shown; present ⇒ hidden until the server says the switch is on.
   */
  requiredFeature?: NavFeature;
}

export interface StudioFooterItem {
  id: string;
  label: string;
  desc?: string;
  href: string;
  icon: LucideIcon;
  /** If true, opens in new tab + shows external-link affordance */
  external?: boolean;
  /** PRD-244 W0: same role gate as the classic footer (Settings is admin-only there). */
  requiredRole?: 'admin';
}

export const STUDIO_MENU_PRIMARY: StudioMenuItem[] = [
  // OPERATIONS — daily-use surfaces
  { id: 'chat',     label: 'Chat',             desc: 'Your AI workspace',                  href: '/chat',           icon: MessagesSquare,    group: 'OPERATIONS' },
  { id: 'rooms',    label: ROOMS_LABEL,        desc: 'People and agents, together',        href: ROOMS_HREF,        icon: Hash,              group: 'OPERATIONS', requiredFeature: 'rooms' },
  { id: 'cmd',      label: 'Command Centre',   desc: 'Your AI workforce at a glance',      href: '/command-center', icon: LayoutDashboard,   group: 'OPERATIONS' },
  { id: 'assign',   label: 'Assignments',      desc: 'Plan, schedule & orchestrate',       href: '/assignments',    icon: ClipboardList,     group: 'OPERATIONS' },
  { id: 'deliv',    label: 'Deliverables',     desc: 'Files, code & agent output',         href: '/deliverables',   icon: Package,           group: 'OPERATIONS' },

  // WORKFORCE — managing agents + capabilities
  { id: 'agents',   label: 'Agent Management', desc: 'Manage AI agents and skills',        href: '/agents',         icon: Bot,               group: 'WORKFORCE' },
  { id: 'tools',    label: 'Tools & Integrations', desc: 'Development and utility tools',  href: '/tools',          icon: PlugZap,           group: 'WORKFORCE' },
  { id: 'kb',       label: 'Knowledge Base',   desc: 'Documents, databases & code',        href: '/documents',      icon: Library,           group: 'WORKFORCE' },
  { id: 'market',   label: 'Marketplace',      desc: 'Discover agents, playbooks',         href: '/marketplace',    icon: Store,             group: 'WORKFORCE' },

  // WORKSPACE — admin + decision economics
  { id: 'team',     label: 'Team Management',  desc: 'Manage workspace members',           href: '/team',           icon: Users,             group: 'WORKSPACE', requiredExposure: 'team' },
  { id: 'analytics',label: 'Analytics',        desc: 'Performance, costs & insights',      href: '/analytics',      icon: TrendingUp,        group: 'WORKSPACE', requiredExposure: 'analytics' },
  { id: 'admin',    label: 'Workspace Admin',  desc: 'Manage all workspaces',              href: '/admin/workspaces', icon: Building2,       group: 'WORKSPACE', requiredRole: 'admin' },
];

export const STUDIO_MENU_FOOTER: StudioFooterItem[] = [
  { id: 'docs',     label: 'Docs',     href: 'https://docs.automatos.app', icon: BookOpen, external: true },
  { id: 'settings', label: 'Settings', desc: 'Profile, API keys, preferences', href: '/settings', icon: Settings, requiredRole: 'admin' },
];

/**
 * Resolve active menu id from a pathname.
 * Falls through to the longest-match route in STUDIO_MENU_PRIMARY.
 */
export function resolveActiveMenuId(pathname: string): string | null {
  // Special case: /chat/[id] → 'chat'
  if (pathname.startsWith('/chat')) return 'chat';
  if (pathname.startsWith('/missions/')) return 'assign'; // mission detail nests under Assignments
  if (pathname.startsWith('/activity')) return 'cmd';     // /activity/execution/[id] detail pages sit under Command Centre
  if (pathname.startsWith('/marketplace')) return 'market';
  if (pathname.startsWith('/admin')) return 'admin';
  if (pathname.startsWith('/playbooks')) return 'assign';
  if (pathname.startsWith('/settings')) return 'settings';
  if (pathname.startsWith('/deliverables')) return 'deliv';

  // Exact-href match
  const direct = STUDIO_MENU_PRIMARY.find((m) => m.href === pathname);
  if (direct) return direct.id;

  // Prefix match
  const prefix = STUDIO_MENU_PRIMARY.find(
    (m) => pathname.startsWith(m.href + '/') || pathname === m.href
  );
  return prefix?.id ?? null;
}
