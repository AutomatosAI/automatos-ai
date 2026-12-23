'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { ExternalLink, PanelLeftClose, PanelLeftOpen } from 'lucide-react';
import { activeMenuIds, type ActiveMenuIds } from '@/lib/menu/active';
import { menuIcon } from '@/lib/menu/icons';
import { useNavMenuState } from './nav-sub-entries/use-nav-menu';
import type { MenuEntry, MenuSection } from '@/lib/menu/types';
import { StudioMenuUnavailable } from './menu-unavailable';
import { NO_ACTIVE_IDS, navEntryViews, type NavEntryView, type OpenChoices } from './nav-sub-entries/model';
import { RailSubMenu } from './nav-sub-entries/rail-sub-menu';
import { CurrentSectionNote, SubEntryGroup, type SubEntryLook } from './nav-sub-entries/sub-entry-group';
import { useOpenChoices, type SetGroupOpen } from './nav-sub-entries/use-open-choices';
import { WorkspaceSwitcher } from './workspace-switcher';

/**
 * StudioSidebar — SIDE-B (labelled rail, 232px) per CD's shell delivery.
 *
 * PRD-288 §9.4: the menu core serves (lib/menu), drawn as served — one group per section, headed
 * by its label (a module's section is one more group, after core's), then the footer (Docs
 * external + Settings). Core already applied the edition, role and plan rules. Workspace switcher
 * above the menu.
 *
 * PRD-291 §4.10: an entry with sub-entries draws them (nav-sub-entries/). Expanded, its name goes
 * to its first sub-entry and opens the group, a chevron only opens or closes it, and the
 * sub-entries hang under it; collapsed, its icon carries a corner mark and opens a small menu of
 * them beside the rail. Which entry and sub-entry are active comes only from `activeMenuIds`.
 *
 * Supports collapse to the 60px icon-rail via `collapsed` + `onToggle`. State is
 * owned by MainLayout (persisted to localStorage).
 *
 * Renders under `.studio` scope only (gated by MainLayout). Wire workspace
 * data + sign-out handlers in via props when integrating with Clerk.
 */

export interface StudioSidebarProps {
  workspaceName?: string;
  workspaceMark?: string;
  alerts?: Record<string, string | number>;
  /** Collapse to icon-rail (60px). Defaults false. */
  collapsed?: boolean;
  /** Toggle handler. If absent, the toggle button is hidden. */
  onToggle?: () => void;
  /** Called when a navigation or footer link is followed (e.g. to close a mobile sheet). */
  onNavigate?: () => void;
}

/** PRD-291 §4.10: Studio's look for a group's chevron and sub-entries (the `.sh-*` rules in globals.css). */
const STUDIO_SUB_ENTRY_LOOK: SubEntryLook = {
  row: 'sh-entry-row',
  toggle: 'sh-chev',
  toggleIcon: 'sh-chev-ic',
  list: 'sh-subs',
  item: 'sh-sub',
  itemPage: 'active',
  itemRest: '',
  // PRD-292 §4.4: a sub-entry's count, a small muted pill after its label, in the `.sh-ct` count's type.
  count: 'ml-auto shrink-0 rounded-full bg-secondary px-1.5 font-mono text-[9.5px] font-semibold leading-4 text-muted-foreground',
};

type Alert = string | number | undefined;

interface StudioEntryLinkProps {
  view: NavEntryView;
  collapsed: boolean;
  alert: Alert;
  onClick?: () => void;
}

/**
 * An entry's link: the whole entry when it has no sub-entries, its name when it has some. The
 * entry that is the page has the fill; one that holds the page is marked (`holds`), with no fill.
 */
function StudioEntryLink({ view, collapsed, alert, onClick }: StudioEntryLinkProps) {
  const { entry: m, isPage, holdsPage } = view;
  const Icon = menuIcon(m.icon);
  return (
    <Link
      href={view.href}
      className={`sh-item${isPage ? ' active' : ''}${holdsPage ? ' holds' : ''}`}
      aria-current={isPage ? 'page' : undefined}
      title={collapsed ? m.label : m.description ?? undefined}
      onClick={onClick}
    >
      <Icon className="sh-ic" strokeWidth={1.6} />
      {!collapsed && <span>{m.label}</span>}
      <CurrentSectionNote holdsPage={holdsPage} />
      {!collapsed && alert != null && (
        <span className={`sh-ct${typeof alert === 'string' && alert === '!' ? ' alert' : ''}`}>{alert}</span>
      )}
    </Link>
  );
}

interface StudioNavEntryProps {
  view: NavEntryView;
  collapsed: boolean;
  alert: Alert;
  onOpenChange: SetGroupOpen;
  onNavigate?: () => void;
}

/** One entry: a plain link, a group with its sub-entries, or (collapsed) an icon opening their menu. */
function StudioNavEntry({ view, collapsed, alert, onOpenChange, onNavigate }: StudioNavEntryProps) {
  if (!view.hasSubEntries) return <StudioEntryLink view={view} collapsed={collapsed} alert={alert} onClick={onNavigate} />;
  if (collapsed) {
    const Icon = menuIcon(view.entry.icon);
    const lit = view.isPage || view.holdsPage;
    return (
      <RailSubMenu
        view={view}
        triggerClassName={`sh-item${lit ? ' active' : ''}`}
        icon={<Icon className="sh-ic" strokeWidth={1.6} aria-hidden />}
      />
    );
  }
  const openGroup = () => {
    onOpenChange(view.entry.id, true);
    onNavigate?.();
  };
  return (
    <SubEntryGroup
      view={view}
      look={STUDIO_SUB_ENTRY_LOOK}
      onOpenChange={onOpenChange}
      onNavigate={onNavigate}
      name={<StudioEntryLink view={view} collapsed={false} alert={alert} onClick={openGroup} />}
    />
  );
}

interface StudioNavGroupProps {
  section: MenuSection;
  collapsed: boolean;
  ids: ActiveMenuIds;
  choices: OpenChoices;
  alerts: Record<string, string | number>;
  onOpenChange: SetGroupOpen;
  onNavigate?: () => void;
}

/** One served section: its heading (a rule when collapsed), then its entries. */
function StudioNavGroup({ section, collapsed, ids, choices, alerts, onOpenChange, onNavigate }: StudioNavGroupProps) {
  return (
    <div>
      {!collapsed && <div className="sh-group">{section.label}</div>}
      {collapsed && <div className="sh-group-rule" aria-hidden />}
      {navEntryViews(section.entries, ids, choices).map((view) => (
        <StudioNavEntry
          key={view.entry.id}
          view={view}
          collapsed={collapsed}
          alert={alerts[view.entry.id]}
          onOpenChange={onOpenChange}
          onNavigate={onNavigate}
        />
      ))}
    </div>
  );
}

/** One footer entry: Docs opens in a new tab with the external-link mark; Settings is a menu item. */
function StudioFooterItem({
  m,
  collapsed,
  isActive,
  onNavigate,
}: {
  m: MenuEntry;
  collapsed: boolean;
  isActive: boolean;
  onNavigate?: () => void;
}) {
  const Icon = menuIcon(m.icon);
  const title = collapsed ? m.label : m.description ?? undefined;
  if (m.external) {
    return (
      <a
        href={m.href}
        target="_blank"
        rel="noopener noreferrer"
        className="sh-item"
        title={title}
        onClick={onNavigate}
      >
        <Icon className="sh-ic" strokeWidth={1.6} />
        {!collapsed && (
          <>
            <span>{m.label}</span>
            <ExternalLink
              style={{
                width: 11,
                height: 11,
                color: 'hsl(var(--muted-foreground))',
                marginLeft: 'auto',
              }}
            />
          </>
        )}
      </a>
    );
  }
  return (
    <Link
      href={m.href}
      className={`sh-item${isActive ? ' active' : ''}`}
      aria-current={isActive ? 'page' : undefined}
      title={title}
      onClick={onNavigate}
    >
      <Icon className="sh-ic" strokeWidth={1.6} />
      {!collapsed && <span>{m.label}</span>}
    </Link>
  );
}

// PRD-304 Wave 1: renders the static workspace card when solo and opens
// WorkspaceSwitcher when GET /api/workspaces returns 2+ active workspaces.
export function StudioSidebar({
  workspaceName = 'Automatos AI',
  workspaceMark,
  alerts = {},
  collapsed = false,
  onToggle,
  onNavigate,
}: StudioSidebarProps) {
  const pathname = usePathname();
  const { status, menu } = useNavMenuState();
  const ids = pathname && menu ? activeMenuIds(menu, pathname) : NO_ACTIVE_IDS;
  const [choices, setGroupOpen] = useOpenChoices(ids.entryId);
  const mark = workspaceMark ?? workspaceName.slice(0, 1).toUpperCase();

  return (
    <aside
      className={`sh-side${collapsed ? ' collapsed' : ''}`}
    >
      {/* Brand row */}
      <div className="sh-brand-row">
        <Link
          href="/"
          className="sh-brand"
          style={{ fontSize: 17 }}
          aria-label="Automatos home"
          onClick={onNavigate}
        >
          <span className="sh-glyph" />
          {!collapsed && <span>automatos</span>}
        </Link>
        {/* PRD-180 S2 (F038): removed the fabricated ``v0.11`` version literal —
            no truthful version source exists to render, so the honest fix is to
            drop it rather than display a made-up number. */}
        {onToggle && (
          <button
            type="button"
            className="sh-toggle"
            onClick={onToggle}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? (
              <PanelLeftOpen style={{ width: 14, height: 14, strokeWidth: 1.6 }} />
            ) : (
              <PanelLeftClose style={{ width: 14, height: 14, strokeWidth: 1.6 }} />
            )}
          </button>
        )}
      </div>

      {/* Workspace identity & switcher (PRD-304 Wave 1) */}
      <WorkspaceSwitcher workspaceName={workspaceName} workspaceMark={mark} collapsed={collapsed} />

      {/* Primary menu — the served sections, grouped */}
      <nav style={{ flex: 1, overflow: 'hidden auto' }} aria-label="Main">
        {menu?.sections.map((section) => (
          <StudioNavGroup
            key={section.id}
            section={section}
            collapsed={collapsed}
            ids={ids}
            choices={choices}
            alerts={alerts}
            onOpenChange={setGroupOpen}
            onNavigate={onNavigate}
          />
        ))}
        {status === 'failed' && <StudioMenuUnavailable collapsed={collapsed} />}
      </nav>

      {/* Footer — the served footer (Docs external + Settings) */}
      <div className="sh-footer">
        {menu?.footer.map((m) => (
          <StudioFooterItem key={m.id} m={m} collapsed={collapsed} isActive={ids.entryId === m.id} onNavigate={onNavigate} />
        ))}
        {/* PRD-180 S2 (F038): removed the fabricated mini-stats block
            (tick 5s / $/dec $0.0027 / cache 68%). Those numbers were hardcoded
            literals, not real telemetry — a lie in the chrome corrodes trust in
            every real metric. Deleted rather than wired (no real source here). */}
      </div>
    </aside>
  );
}
