# Navigation & Layout

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/app/deliverables/__tests__/deliverables-route.test.tsx](frontend/app/deliverables/__tests__/deliverables-route.test.tsx)
- [frontend/app/deliverables/page.tsx](frontend/app/deliverables/page.tsx)
- [frontend/app/tools/__tests__/tools-route.test.tsx](frontend/app/tools/__tests__/tools-route.test.tsx)
- [frontend/app/tools/page.tsx](frontend/app/tools/page.tsx)
- [frontend/components/__tests__/prd244-w3-style-tone.test.ts](frontend/components/__tests__/prd244-w3-style-tone.test.ts)
- [frontend/components/__tests__/studio-honest-chrome.test.ts](frontend/components/__tests__/studio-honest-chrome.test.ts)
- [frontend/components/assignments/assignments-missions-grid.tsx](frontend/components/assignments/assignments-missions-grid.tsx)
- [frontend/components/assignments/assignments-page.tsx](frontend/components/assignments/assignments-page.tsx)
- [frontend/components/assignments/assignments-playbooks-grid.tsx](frontend/components/assignments/assignments-playbooks-grid.tsx)
- [frontend/components/deliverables/socials/__tests__/socials-shells.test.tsx](frontend/components/deliverables/socials/__tests__/socials-shells.test.tsx)
- [frontend/components/deliverables/studio/__tests__/deliverables-studio.test.tsx](frontend/components/deliverables/studio/__tests__/deliverables-studio.test.tsx)
- [frontend/components/deliverables/studio/deliverables-studio.tsx](frontend/components/deliverables/studio/deliverables-studio.tsx)
- [frontend/components/layout/header.tsx](frontend/components/layout/header.tsx)
- [frontend/components/layout/mobile-sidebar.tsx](frontend/components/layout/mobile-sidebar.tsx)
- [frontend/components/layout/sidebar.tsx](frontend/components/layout/sidebar.tsx)
- [frontend/components/missions/mission-list.tsx](frontend/components/missions/mission-list.tsx)
- [frontend/components/tools/__tests__/tools-studio-variant.test.ts](frontend/components/tools/__tests__/tools-studio-variant.test.ts)
- [frontend/components/ui/__tests__/theme-toggle.test.tsx](frontend/components/ui/__tests__/theme-toggle.test.tsx)
- [frontend/components/workflows/playbook-execution-config.tsx](frontend/components/workflows/playbook-execution-config.tsx)
- [frontend/components/workflows/playbook-preview-panel.tsx](frontend/components/workflows/playbook-preview-panel.tsx)
- [frontend/components/workflows/playbook-schedule-config.tsx](frontend/components/workflows/playbook-schedule-config.tsx)
- [frontend/components/workflows/playbook-step-builder.tsx](frontend/components/workflows/playbook-step-builder.tsx)
- [frontend/components/workflows/playbooks-tab.tsx](frontend/components/workflows/playbooks-tab.tsx)
- [frontend/components/workflows/view-playbook-modal.tsx](frontend/components/workflows/view-playbook-modal.tsx)
- [frontend/hooks/use-assignments-api.ts](frontend/hooks/use-assignments-api.ts)
- [frontend/hooks/use-studio-theme.ts](frontend/hooks/use-studio-theme.ts)
- [frontend/lib/deliverables/tabs.ts](frontend/lib/deliverables/tabs.ts)
- [frontend/lib/menu/active.ts](frontend/lib/menu/active.ts)
- [frontend/lib/menu/store.ts](frontend/lib/menu/store.ts)
- [orchestrator/services/core_menu/entries.py](orchestrator/services/core_menu/entries.py)
- [orchestrator/api/assignments.py](orchestrator/api/assignments.py)

</details>



## Purpose and Scope

This page documents the frontend layout shell and navigation: Classic and Studio sidebars, responsive navigation, headers and profile controls, the menu core serves, and how each shell draws it. It also describes how route state maps to navigation state and how pages opt into Studio and full-bleed layouts. [frontend/components/layout/main-layout.tsx:18-27](), [frontend/components/layout/sidebar.tsx:33-35](), [frontend/app/tools/page.tsx:8-27]()

Sources: [frontend/components/layout/main-layout.tsx:18-27](), [frontend/components/layout/sidebar.tsx:33-35](), [frontend/app/tools/page.tsx:8-27]()

---

## Navigation Architecture Overview

`MainLayout` is the composition point for the page shell. It imports the Classic `Sidebar`, `MobileSidebar`, and `Header`, the Studio `StudioSidebar` and `StudioHeader`, and the floating `AutoWidget`. It also reads viewport and theme state through hooks like `useIsTabletOrBelow` and `useIsStudio`. [frontend/components/layout/main-layout.tsx:4-16]()

The layout exposes a `fullBleed` prop for content that needs a full-height, unconstrained content region; its documented intent is for full-canvas surfaces such as chat. In the Studio desktop shell, `fullBleed` selects a flex-based main region, while the ordinary branch applies page padding and a maximum-width wrapper. [frontend/components/layout/main-layout.tsx:18-27](), [frontend/components/layout/main-layout.tsx:70-100]()

`StudioDesktopShell` owns Studio sidebar collapse state through `useStudioSidebarCollapsed`. The hook restores the preference from `localStorage` and writes it on toggle; if storage is blocked, the rail still toggles for the current render but the preference is not persisted. [frontend/components/layout/main-layout.tsx:36-63]()

The Classic shell maintains its own `sidebarCollapsed` and `mobileMenuOpen` state. Its menu handler opens the mobile sheet when `isMobileLayout` is true and toggles the desktop sidebar otherwise. [frontend/components/layout/main-layout.tsx:145-155]()

**Diagram: Layout component and code entities**

```mermaid
graph TB
    MainLayout["MainLayout<br/>main-layout.tsx"] --> useIsStudio["useIsStudio<br/>use-studio-theme"]
    MainLayout --> useIsTabletOrBelow["useIsTabletOrBelow<br/>use-mobile"]
    MainLayout --> StudioDesktopShell["StudioDesktopShell<br/>main-layout.tsx"]
    MainLayout --> ClassicShell["ClassicShell<br/>main-layout.tsx"]
    StudioDesktopShell --> StudioSidebar["StudioSidebar<br/>studio-sidebar.tsx"]
    StudioDesktopShell --> StudioHeader["StudioHeader<br/>studio-header.tsx"]
    ClassicShell --> Sidebar["Sidebar<br/>sidebar.tsx"]
    ClassicShell --> MobileSidebar["MobileSidebar<br/>mobile-sidebar.tsx"]
    ClassicShell --> Header["Header<br/>header.tsx"]
    MainLayout --> AutoWidget["AutoWidget<br/>chat-widget.tsx"]
    StudioDesktopShell --> PageContent["PageContent"]
    ClassicShell --> PageContent
```

Sources: [frontend/components/layout/main-layout.tsx:4-16](), [frontend/components/layout/main-layout.tsx:29-34](), [frontend/components/layout/main-layout.tsx:70-100](), [frontend/components/layout/main-layout.tsx:145-185](), [frontend/components/layout/sidebar.tsx:132-151](), [frontend/components/layout/header.tsx:18-24]()

---

## Sidebar & Navigation Logic

Core serves one menu at `GET /api/menu` (`orchestrator/services/core_menu/`). The server applies the edition, role and plan rules before it answers, so each caller is sent only the entries they may see, plus one section for each module they may use. The browser keeps that menu in a small store (`frontend/lib/menu/`): `MenuLoader` draws the last menu kept on the device at once, then refreshes it from the server, and when none can be loaded and none is kept each shell draws one sentence and a Try again button. [frontend/lib/menu/store.ts:1-14](), [frontend/components/layout/menu-loader.tsx:46](), [orchestrator/services/core_menu/entries.py:1-21]()

Studio's sidebar, the classic rail, the classic phone menu and the theme SDK's `useCoreNav()` all read that store. None of them keeps a list or a filter of its own. The classic rail and the classic phone menu keep only their own look for core's entries (icon and colour by entry id, `classic-nav-items.ts`), and the phone menu shows each entry's served `short_label`. [frontend/components/layout/sidebar.tsx](), [frontend/components/layout/mobile-sidebar.tsx](), [frontend/components/layout/classic-nav-items.ts:50-58]()

### What the Server Serves

Core's entries are in three groups, `OPERATIONS`, `WORKFORCE` and `WORKSPACE`, with Docs and Settings in the footer. Each entry has an id, label, short label, description, href, icon, `icon_key` (the key an admin's own icon choice is read by), an `external` flag and the `match` prefixes it is active on. The server decides who sees what: Team needs an edition that several people share and a plan that shows it, Analytics a plan that shows it, Workspace Admin the edition's admin console and a system admin, Settings a system admin, Rooms (PRD-289, right after Chat) an install with rooms switched on (`ROOMS_ENABLED`), in every edition, and Dashboards (PRD-300, right after Command Center, icon `gauge`, icon key `nav_dashboards`) an install with dashboards switched on (`DASHBOARDS_ENABLED`), in every edition. [orchestrator/services/core_menu/entries.py:62-111]()

| Group or footer | ID | Label | Route | Who is served it |
|---|---|---|---|---|
| `OPERATIONS` | `chat` | Chat | `/chat` | Everyone |
| `OPERATIONS` | `cmd` | Command Center | `/command-center` | Everyone |
| `OPERATIONS` | `assign` | Assignments | `/assignments` | Everyone |
| `OPERATIONS` | `deliv` | Deliverables | `/deliverables` | Everyone |
| `WORKFORCE` | `agents` | Agent Management | `/agents` | Everyone |
| `WORKFORCE` | `tools` | Tools & Integrations | `/tools` | Everyone |
| `WORKFORCE` | `kb` | Knowledge Base | `/documents` | Everyone |
| `WORKFORCE` | `market` | Marketplace | `/marketplace` | Everyone |
| `WORKSPACE` | `team` | Team Management | `/team` | An edition several people share, where the plan shows it |
| `WORKSPACE` | `analytics` | Analytics | `/analytics` | Where the plan shows it |
| `WORKSPACE` | `admin` | Workspace Admin | `/admin/workspaces` | A system admin, where the edition has the console |
| Footer | `docs` | Docs | External | Everyone |
| Footer | `settings` | Settings | `/settings` | A system admin |

Sources: [orchestrator/services/core_menu/entries.py:62-111]()

#### Sub-entries

An entry may also carry `children`: its sub-entries, one level only, each with an `id` (`<entry id>/<slug>`), a `label`, an `href` and the `match` prefixes it is active on, read by the same rule as an entry's. A sub-entry has no gate of its own; it is served with its entry. An entry without sub-entries carries no `children` key, so every other entry, a module's included, is served as before, and the schema stays `automatos-menu/v1` (PRD-291 §4.10). A module's entry has none. [orchestrator/services/core_menu/entries.py](), [frontend/lib/menu/README.md]()

| Entry | Sub-entry ID | Label | Route |
|---|---|---|---|
| `cmd` | `cmd/summary` | Summary | `/command-center` |
| `cmd` | `cmd/board` | Board | `/command-center/board` |
| `cmd` | `cmd/calendar` | Calendar | `/command-center/calendar` |
| `cmd` | `cmd/activity` | Activity | `/command-center/activity` |
| `cmd` | `cmd/watchlist` | Watchlist | `/command-center/watchlist` |
| `cmd` | `cmd/questions` | Questions | `/command-center/questions` |
| `cmd` | `cmd/governance` | Governance | `/command-center/governance` |
| `agents` | `agents/roster` | Roster | `/agents` |
| `agents` | `agents/org-chart` | Org Chart | `/agents/org-chart` |
| `agents` | `agents/skills` | Skills | `/agents/skills` |
| `kb` | `kb/documents` | Documents | `/documents` |
| `kb` | `kb/database` | Database | `/documents/database` |
| `kb` | `kb/codegraph` | CodeGraph | `/documents/codegraph` |
| `kb` | `kb/knowledge-graph` | Knowledge Graph | `/documents/knowledge-graph` |
| `kb` | `kb/memory` | Memory | `/documents/memory` |

Command Center's sections (PRD-292 §4.3): `/command-center` and an unknown section's address mark Summary, by the longest prefix; the entry keeps `/activity` in its own `match`, where no section is marked. Core's own menus draw a count beside Summary (Needs you), Questions and Watchlist, read only while those sub-entries are on screen; themes show none (PRD-292 §4.4, [frontend/lib/menu/README.md]()).

**Diagram: From the server's menu to each shell**

```mermaid
flowchart LR
    Server["GET /api/menu<br/>core_menu"] --> Loader["MenuLoader"]
    Kept["menu kept on the device"] --> Loader
    Loader --> Store["lib/menu store"]
    Store --> StudioRail["StudioSidebar"]
    Store --> ClassicRail["Sidebar"]
    Store --> MobileRail["MobileSidebar"]
    Store --> CoreNav["useCoreNav in the theme SDK"]
```

Sources: [frontend/lib/menu/store.ts:1-14](), [frontend/components/layout/menu-loader.tsx:46]()

### Active Route Resolution

`resolveActiveEntryId(menu, pathname)` is the one resolver all four readers use. An entry is active on a path equal to one of its served `match` prefixes or under it at a path-segment boundary; a prefix that ends in `/` matches by plain prefix. When several entries match, the longest prefix wins, and the footer's entries count too. [frontend/lib/menu/active.ts:11-39]()

Within the active entry, `resolveActiveChildId(menu, pathname)` gives the sub-entry whose `match` is the longest prefix of the path by the same rule, or null when the entry has none or none matches: `/agents`, `/agents/new` and an agent's page give `agents/roster`, `/agents/org-chart` gives `agents/org-chart`. The entry is then drawn as holding the active page, and the sub-entry as the active page. `activeMenuIds(menu, pathname)` returns both ids at once for the shells. [frontend/lib/menu/active.ts]()

### The menu's names in the browser tab and in ⌘K

Two readers take a page's name from the same served menu, so a page renamed there is renamed in both (PRD-315 8.1, 8.2). `PageTitle`, mounted once in the providers, puts the page's name before the product's in the browser tab, or the name of the one thing the page shows once it has loaded (an agent, a Mission, a chat, a room). The server's title stays as the first paint, for someone signed out, and on a page the server titles itself. ⌘K searches every entry and sub-entry, then the Settings sections the person may open. [frontend/components/layout/page-title.tsx](), [frontend/hooks/use-page-name.ts](), [frontend/lib/menu/pages.ts](), [frontend/hooks/use-global-search.ts]()

---

## Header & Profile Menu

### Header Architecture

The Classic `Header` accepts an `onMenuClick` callback and renders a menu button, Automatos branding, a Help and documentation dropdown, a theme toggle, a notification bell, and an edition-dependent profile control. It also renders `CreditBalancePill` only when `isSaaS` is true. [frontend/components/layout/header.tsx:18-35](), [frontend/components/layout/header.tsx:37-49](), [frontend/components/layout/header.tsx:52-105]()

`StudioHeader` renders a search control followed by `StudioHeaderUtilities`. The utilities component includes the hosted-edition credit pill, Help dropdown, notifications, theme toggle, and the profile control. [frontend/components/layout/studio-header.tsx:28-49](), [frontend/components/layout/studio-header.tsx:51-60](), [frontend/components/layout/studio-header.tsx:62-117]()

### Profile Menu vs User Profile Button

The Classic header uses `isSaaS` to select `ProfileMenu` for the hosted edition and `UserProfileButton` otherwise. Its comments characterize `ProfileMenu` as the account menu and `UserProfileButton` as a sign-in affordance when signed out; they also note that the local edition has no accounts. [frontend/components/layout/header.tsx:101-105]()

**Diagram: Header utilities and edition-dependent profile control**

```mermaid
graph LR
    ClassicHeader["Header<br/>header.tsx"] --> ClassicHelp["HelpDropdown"]
    ClassicHeader --> ClassicTheme["ThemeToggle"]
    ClassicHeader --> ClassicNotifications["NotificationBell"]
    StudioHeader["StudioHeader<br/>studio-header.tsx"] --> StudioUtilities["StudioHeaderUtilities"]
    StudioUtilities --> StudioHelp["HelpDropdown"]
    StudioUtilities --> StudioTheme["ThemeToggle"]
    StudioUtilities --> StudioNotifications["NotificationBell"]
    ClassicHeader --> SaaSChoice["isSaaS"]
    StudioUtilities --> SaaSChoice
    SaaSChoice --> ProfileMenu["ProfileMenu"]
    SaaSChoice --> UserProfileButton["UserProfileButton"]
    SaaSChoice --> CreditPill["CreditBalancePill"]
```

Sources: [frontend/components/layout/header.tsx:3-16](), [frontend/components/layout/header.tsx:52-105](), [frontend/components/layout/studio-header.tsx:3-17](), [frontend/components/layout/studio-header.tsx:56-117]()

---

## Mobile Sidebar

The Classic shell tracks `mobileMenuOpen` and uses it in a `Sheet` when the layout is mobile. [frontend/components/layout/main-layout.tsx:145-155](), [frontend/components/layout/main-layout.tsx:183-185]()

`MobileSidebar` receives an `onNavigate` callback. It renders the served menu's entries, links to their served hrefs, and calls `onNavigate` when selected. Its navigation links use a minimum 48-pixel height and show the item label and description alongside an icon. The mobile sidebar also renders a branded header above the navigation list. [frontend/components/layout/mobile-sidebar.tsx:30-32](), [frontend/components/layout/mobile-sidebar.tsx:137-175](), [frontend/components/layout/mobile-sidebar.tsx:187-200]()

**Diagram: Classic mobile menu interaction**

```mermaid
sequenceDiagram
    participant User
    participant Header as Header
    participant Shell as ClassicShell
    participant Sheet as Sheet
    participant Mobile as MobileSidebar

    User->>Header: Click menu button
    Header->>Shell: onMenuClick
    Shell->>Shell: setMobileMenuOpen true
    Shell->>Sheet: open true
    User->>Mobile: Select navigation link
    Mobile->>Shell: onNavigate
    Shell->>Sheet: Update open state
```

Sources: [frontend/components/layout/header.tsx:18-35](), [frontend/components/layout/main-layout.tsx:145-155](), [frontend/components/layout/mobile-sidebar.tsx:30-32](), [frontend/components/layout/mobile-sidebar.tsx:152-175]()

---

## Studio Shell & Full-Bleed Layout Patterns

The Studio shell renders `StudioSidebar` and `StudioHeader`, with a `main` content area. Its normal content branch applies responsive padding and a centered wrapper capped at `1720px`; the `fullBleed` branch instead renders children in a flex column without that wrapper. [frontend/components/layout/main-layout.tsx:70-100]()

Studio sidebar collapse state is owned by `MainLayout` and stored under `studioSidebarCollapsed` in local storage. [frontend/components/layout/main-layout.tsx:36-63](), [frontend/components/layout/main-layout.tsx:76-80]()

`useIsStudio()` reads the optional UI-style context and returns `false` if the provider is absent. `useActiveTheme()` reads the active theme from that context, and `useThemeLayout()` determines whether the theme renders, falls back, or remains pending based on the active theme’s `minWidth` and viewport-width state. [frontend/hooks/use-studio-theme.ts:7-21](), [frontend/hooks/use-studio-theme.ts:23-29](), [frontend/hooks/use-studio-theme.ts:31-52]()

Pages use `useIsStudio()` to select style-specific content. `ToolsPage` renders `ToolsDashboard variant="studio"` inside `MainLayout fullBleed` when Studio is active and uses the ordinary `MainLayout` and default dashboard variant otherwise. [frontend/app/tools/page.tsx:8-27]()

`DeliverablesPage` follows the same two-style pattern: it renders `DeliverablesStudio` in a full-bleed layout for Studio and the Classic deliverables tabs otherwise. The page’s comments state that both styles use Classic below 1024 pixels pending the mobile pass. [frontend/app/deliverables/page.tsx:47-63](), [frontend/app/deliverables/page.tsx:96-105](), [frontend/app/deliverables/page.tsx:107-184]()

**Diagram: Page selection to shell and full-bleed content**

```mermaid
flowchart LR
    ToolsPage["ToolsPage"] --> IsStudio["useIsStudio"]
    IsStudio -->|true| StudioTools["ToolsDashboard variant studio"]
    StudioTools --> FullBleedTools["MainLayout fullBleed"]
    IsStudio -->|false| ClassicTools["ToolsDashboard"]
    ClassicTools --> ClassicLayout["MainLayout"]
    DeliverablesPage["DeliverablesPage"] --> DeliverablesIsStudio["useIsStudio"]
    DeliverablesIsStudio -->|true| DeliverablesStudio["DeliverablesStudio"]
    DeliverablesStudio --> DeliverablesFullBleed["MainLayout fullBleed"]
    DeliverablesIsStudio -->|false| ClassicDeliverables["Classic deliverables tabs"]
    ClassicDeliverables --> ClassicDeliverablesLayout["MainLayout"]
```

Sources: [frontend/app/tools/page.tsx:8-27](), [frontend/app/deliverables/page.tsx:47-63](), [frontend/app/deliverables/page.tsx:96-108](), [frontend/components/layout/main-layout.tsx:70-100]()

---