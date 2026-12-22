# Page Rules

Five rules for every page of the web app, new or changed (PRD-315). They keep pages short, and keep what a person came for on the first screen. For each rule this page says what it means, which shared part does it, and how it is checked.

| Rule | In one line |
|---|---|
| [Fold](#1-fold) | A long page shows its cards closed, each with its state in one line. |
| [Main job first](#2-main-job-first) | What people came for starts in the top half of the first screen. |
| [One row of tabs](#3-one-row-of-tabs) | Sub-pages are in the sidebar; a page has at most one row of tabs. |
| [One name](#4-one-name) | A page has the same name everywhere it is named. |
| [One number](#5-one-number) | A figure is counted in one place. |

## 1. Fold

A page with three or more cards folds. So does a card with more than six rows.

- Cards start closed. A closed card says its state in one line: "Every Monday at 09:00", not "Choose when it runs".
- Above the cards are Open all and Close all.
- The page remembers what a person opened, in their browser.
- A link to something inside a closed card opens the card first.
- A card stays open when it raises an alarm, or when it holds the answer most people came for. Default model on Models is one.
- A closed card with an edit not yet saved says "Unsaved", and keeps the edit.

The parts are in `frontend/components/shared/fold/`, for every page:

| Part | What it does |
|---|---|
| `SettingsCard` (`settings-card.tsx`) | A card that opens and closes: a real button with `aria-expanded`, the line on the closed card (`summary`), the "Changed" and "Unsaved" marks. `alwaysOpen` for a card that never folds. |
| `OpenCloseAll` (`settings-card.tsx`) | The two links above the cards. |
| `useCardState` (`use-card-state.ts`) | Which cards are open, and the memory of it. |
| `openFoldsFor` (`open-folds.ts`) | Opens the cards around a link's target. The Settings shell calls it; a section never does. |

### A folding card with its memory and an anchor

```tsx
import { OpenCloseAll, SettingsCard } from '@/components/shared/fold/settings-card'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { useCardState } from '@/components/shared/fold/use-card-state'

// Outside the component: the list must be the same one on every render.
const CARD_IDS = ['delivery', 'format'] as const
/** Kept in this browser as `automatos-open-cards.settings.reports`. */
const KEPT_AS = 'settings.reports'

export function ReportsCards({ reports }: { readonly reports: ReportSettings }) {
  const cards = useCardState(CARD_IDS, 'closed', KEPT_AS)
  return (
    <>
      <OpenCloseAll cards={cards} />
      <SettingsCard
        id="report-delivery"
        title="Delivery"
        description="When a report is sent, and to whom."
        summary={`${reports.day} at ${reports.time}, to ${reports.people.length} people`}
        {...cards.bind('delivery')}
      >
        <SettingRow id="report-day" label="Day" control={<DayPicker value={reports.day} />} />
        <SettingRow id="report-time" label="Time" control={<TimePicker value={reports.time} />} />
      </SettingsCard>
      <SettingsCard
        title="Format"
        description="What a report looks like."
        summary={reports.format}
        {...cards.bind('format')}
      >
        <SettingRow label="File" control={<FormatPicker value={reports.format} />} />
      </SettingsCard>
    </>
  )
}
```

- **Memory.** The third argument of `useCardState` is the page's name to keep the choice under: `settings.<section>` in Settings. Without it the choice lasts only while the page is drawn. In a browser that refuses storage the cards still fold.
- **Anchor.** Give the card or the row an `id`. `/settings/reports#report-day` then opens Delivery and scrolls to Day, with no code in the section. A row that Settings search lists takes `id={settingAnchor(category, key)}` (`frontend/components/settings/shell/settings-register.ts`), so a search result lands on it.
- **What is wrong starts open.** `useCardState` also takes a function: `(id) => (failing.has(id) ? 'open' : 'closed')`. Keep the same function from one render to the next (`useCallback`, or one outside the component).
- **Rows stay in the page.** A closed card hides its rows and does not remove them, so what was typed in them is kept. A test that looks for a row in a closed card finds it: check that it is visible, not only that it is there.

## 2. Main job first

What people came for starts in the top half of the first screen. Numbers, promotions and developer tools come after it.

- A page's main list comes first: its first item can be seen at 1440 x 900 before anyone scrolls, and starts within two screens on a phone.
- A row that repeats is one row with a count (`frontend/components/activity/run-groups.ts`).
- Four ways to add something are one Add button with a menu (`frontend/components/tools/add-menu.tsx`).
- In Settings the section frame (`section-frame.tsx`) has two columns. What a person changes goes in the main one. Facts, last results and tests go in the side one (`SideCard`).
- On Command Center the numbers fold to one line (`frontend/components/command-center/numbers-fold.tsx`).
- An explanation is one line under the title. A longer one goes in the docs, with a link.

## 3. One row of tabs

A page has at most one row of tabs, right above what the tabs change. Sub-pages are in the sidebar.

- For the row of tabs use `FilterTabs` (`frontend/components/shared/filter-tabs.tsx`).
- For a sub-page add a sub-entry to the menu the server sends (`frontend/lib/menu/README.md`). Every menu draws it.
- Tabs inside a tab are two pages: make one of them a sub-page.

## 4. One name

The menu label, the page title, the browser tab and the search result use the same words. Buttons that do the same thing do too.

- A Settings section's name is its `label` in `frontend/lib/settings/sections.ts`. The list, the head, the browser tab and both searches read it from there, so never type it again.
- A main page's name is its label in the menu the server sends (`frontend/lib/menu/`). The browser tab and ⌘K read it from there (`frontend/lib/menu/pages.ts`). The heading is written in the page with the same words, and a test compares the two. A page with sub-pages heads each with its own label, and puts the name of the whole above it: "Command Center" over "Board".
- The browser tab says the page's name, then the product's: "Tools & Integrations · Automatos". One component does it for every page (`frontend/components/layout/page-title.tsx`). A page adds nothing for it: only a page with no row in the menu or in Settings is named by hand, in `frontend/lib/page-title.ts`.
- A page about one thing (an agent, a Mission, a chat, a room, a dashboard) shows the thing's name in the tab, once the page has loaded it.
- A page the server gives a title of its own keeps it: the 404, a Marketplace item's link. So does every page for someone signed out.
- ⌘K finds every row of the menu and every Settings section the person may open. A new page is found as soon as it is in the menu. Other words for a Settings section ("theme", "keys") go in its `words`, in `sections.ts`.
- The product's own words (Playbook, Mission, Task, Deliverable) are in the table in `AGENTS.md`.

## 5. One number

A figure is counted in one place, and every page reads it from there.

- What waits for a person is `useNeedsYou` (`frontend/hooks/use-needs-you.ts`), which reads `GET /api/activity/needs-you`. The menu and Command Center show that number; neither counts for itself.
- Never count the rows a page has loaded: a list is cut at its page size. Show the total the server sends.
- When two pages count different things, their labels say so: "Running" and "Running and paused".

## How it is checked

- `e2e/browser/specs/page-lengths.spec.ts` opens each page with a busy workspace's data in a real browser. It fails when a page is longer than its limit, or when it scrolls sideways on a phone. Every run also keeps a picture of each page, light and dark, desktop and phone, in the `page-pictures` artifact. How to read them, and how to add a page: `e2e/browser/README.md`.
- `e2e/browser/specs/main-list-first.spec.ts` opens the pages with a main list. It fails when the first item can't be seen without scrolling, or starts more than two screens down on a phone.
- `frontend/components/layout/__tests__/one-name.test.tsx` walks the menu and Settings: for every row the label, the browser tab and the ⌘K result use the same words.
- `frontend/app/__tests__/page-headings.test.ts` compares each page's heading with its label in the menu.
- The rest is checked by a person, on those pictures: one row of tabs and one number.

## Files

- `frontend/components/shared/fold/settings-card.tsx`
- `frontend/components/shared/fold/use-card-state.ts`
- `frontend/components/shared/fold/open-folds.ts`
- `frontend/components/settings/parts/setting-row.tsx`
- `frontend/components/settings/parts/section-frame.tsx`
- `frontend/components/settings/shell/use-scroll-to-hash.ts`
- `frontend/components/shared/filter-tabs.tsx`
- `frontend/lib/settings/sections.ts`
- `frontend/lib/menu/pages.ts`
- `frontend/lib/page-title.ts`
- `frontend/components/layout/page-title.tsx`
- `frontend/hooks/use-page-name.ts`
- `frontend/hooks/use-needs-you.ts`
- `e2e/browser/specs/page-lengths.spec.ts`
- `e2e/browser/specs/main-list-first.spec.ts`
- `frontend/components/layout/__tests__/one-name.test.tsx`
- `frontend/app/__tests__/page-headings.test.ts`
