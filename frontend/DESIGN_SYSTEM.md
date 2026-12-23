# Automatos AI Platform — Design System

> **This is the authoritative brand reference for the Automatos AI platform.**
> Every developer and AI agent MUST follow these guidelines. Do not invent colors, border-radius values, button styles, or component patterns. If it's not documented here, ask before creating it.

---

## Table of Contents

1. [Brand Identity](#1-brand-identity)
2. [Color System](#2-color-system)
3. [Typography](#3-typography)
4. [Spacing & Layout](#4-spacing--layout)
5. [Border Radius](#5-border-radius)
6. [Glass Morphism & Elevation](#6-glass-morphism--elevation)
7. [Buttons](#7-buttons)
8. [Inputs & Search Bars](#8-inputs--search-bars)
9. [Select / Dropdowns](#9-select--dropdowns)
10. [Tabs & Sub-Navigation](#10-tabs--sub-navigation)
11. [Cards](#11-cards)
12. [Modals / Dialogs](#12-modals--dialogs)
13. [Page Headers](#13-page-headers)
14. [Badges & Labels](#14-badges--labels)
15. [Item States](#15-item-states)
16. [Icons](#16-icons)
17. [Animations & Transitions](#17-animations--transitions)
18. [Dark Theme](#18-dark-theme)
19. [Light Theme](#19-light-theme)
20. [Do's and Don'ts](#20-dos-and-donts)
21. [Shared Components](#21-shared-components) · [21.7 UI-State Primitives](#217-ui-state-primitives-empty-state--loading-state--error-state--delete-confirmation)
22. [Studio Design Language (`sh-*` / `cc-*`)](#22-studio-design-language-sh---cc-)
23. [Canonical Terms](#23-canonical-terms)

---

## 1. Brand Identity

**Automatos AI** is a premium AI orchestration platform. The visual language communicates:
- **Sophistication** — dark surfaces, glass effects, subtle glows
- **Energy** — orange accents that draw attention without overwhelming
- **Clarity** — clean typography, generous spacing, obvious hierarchy
- **Consistency** — every screen feels like the same product

**Logo:** `/public/brand/automatos-mark-hi.png`
**Font:** System font stack (no custom web fonts)
**Icon Library:** Lucide React (exclusively — no other icon libraries)

---

## 2. Color System

All colors are defined as CSS custom properties in `globals.css` using HSL format.
**NEVER use hardcoded hex, rgb, or rgba values in components.** Always reference the CSS variable.

### Core Brand Colors

| Token | Dark Theme | Light Theme | Usage |
|-------|-----------|-------------|-------|
| `--primary` | `16 100% 60%` | `16 100% 50%` | Brand orange. CTAs, focus rings, accents |
| `--background` | `0 0% 6%` | `0 0% 97%` | Page background |
| `--foreground` | `0 0% 98%` | `0 0% 10%` | Primary text |
| `--card` | `0 0% 8%` | `0 0% 100%` | Card / surface background |
| `--card-foreground` | `0 0% 98%` | `0 0% 10%` | Text on cards |
| `--secondary` | `0 0% 12%` | `0 0% 96%` | Secondary surfaces (tab bars, subtle fills) |
| `--muted` | `0 0% 12%` | `0 0% 95%` | Muted backgrounds |
| `--muted-foreground` | `0 0% 65%` | `0 0% 35%` | Secondary / helper text |
| `--border` | `0 0% 15%` | `0 0% 75%` | Borders and dividers |
| `--input` | `0 0% 15%` | `0 0% 75%` | Input borders |
| `--ring` | `16 100% 60%` | `16 100% 50%` | Focus ring (orange) |

### Semantic Colors

| Token | Value | Usage |
|-------|-------|-------|
| `--destructive` | `0 84% 60%` | Delete, error, danger |
| `--success` | `160 84% 39%` | Success states, completed |
| `--warning` | `43 96% 56%` | Warnings, caution |
| `--info` | `217 91% 60%` | Informational |
| `--agent` | `271 91% 65%` | Agent-related UI elements |

`warning` is a fill; for words and icons on a card use `text-warning-ink` (the `--warn-ink` variable).

### Using Colors in Components

```tsx
// CORRECT — uses CSS variable via Tailwind
<div className="bg-primary text-primary-foreground" />
<div className="border-border hover:border-primary/30" />
<div className="text-muted-foreground" />

// WRONG — hardcoded values
<div style={{ color: '#FF6B35' }} />
<div className="text-orange-400" />
<div style={{ background: 'rgba(255, 107, 53, 0.3)' }} />
```

> **Enforced (PRD-169 S3):** `orange-*` Tailwind utilities are **ESLint-blocked** (`no-restricted-syntax` in `.eslintrc.json`). Amber / caution / pending states use the **`warning`** token — `text-warning`, `bg-warning/10`, `border-warning/30`. Hardcoded hex inside `className` (e.g. `text-[#111827]`) is reserved for fixed-palette surfaces only (code editors, markdown renderers, designed gradient cards); never for app chrome, which must read tokens so the light and dark themes both render correctly.
>
> `warning` is a fill: for words and icons on a card use `text-warning-ink`, not `text-warning`.

### Using Color with Opacity

```css
/* CORRECT */
background: hsla(var(--primary) / 0.2);
border-color: hsla(var(--border) / 0.5);

/* WRONG */
background: rgba(255, 107, 53, 0.2);
```

### Gradient Accent

The brand gradient is used for text highlights and accent fills:
```css
/* Defined in globals.css as .gradient-text and .gradient-accent */
background: linear-gradient(135deg, hsl(var(--primary)) 0%, hsl(var(--primary) / 0.8) 100%);
```

---

## 3. Typography

### Font Stack
```css
font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
```

### Monospace (logs, code)
```css
font-family: 'JetBrains Mono', 'Fira Code', 'SF Mono', Monaco, monospace;
```

### Scale

| Element | Tailwind Class | Size |
|---------|---------------|------|
| Page title | `text-3xl font-bold` | 1.875rem / 30px |
| Section heading | `text-2xl font-semibold` | 1.5rem / 24px |
| Card title | `text-lg font-semibold` | 1.125rem / 18px |
| Body text | `text-sm` | 0.875rem / 14px |
| Helper / muted | `text-xs text-muted-foreground` | 0.75rem / 12px |
| Badge text | `text-xs font-semibold` | 0.75rem / 12px |
| Button text | `text-sm font-medium` | 0.875rem / 14px |

---

## 4. Spacing & Layout

Use the Tailwind spacing scale. Standard spacing values:

| Context | Value | Tailwind |
|---------|-------|----------|
| Inline spacing (between icon & text) | 0.5rem | `gap-2` |
| Between form fields | 1rem | `gap-4` or `space-y-4` |
| Card padding | 1.5rem | `p-6` |
| Section spacing | 2rem | `gap-8` or `space-y-8` |
| Page margin | 1.5rem | `p-6` |

### Layout Grid
- Sidebar: fixed width (collapsed ~64px, expanded ~240px)
- Main content: fluid, max-width container
- Cards in grids: `grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6`

---

## 5. Border Radius

**Everything in Automatos is rounded. No sharp corners.**

| Element | Radius | Tailwind | CSS Variable |
|---------|--------|----------|-------------|
| Badges, pills, search bars, select triggers, tabs | Full pill | `rounded-full` | `--radius-full: 9999px` |
| Buttons (default) | Extra large | `rounded-2xl` | `--radius-lg: 1rem` |
| Cards, modals, panels | Extra large | `rounded-2xl` | `--radius-lg: 1rem` |
| Inputs, textareas | Extra large | `rounded-2xl` | `--radius-lg: 1rem` |
| Dropdown menu content | Large | `rounded-xl` | `--radius-md: 0.75rem` |
| Dropdown menu items | Medium | `rounded-lg` | `--radius-sm: 0.5rem` |
| Checkboxes, small controls | Small | `rounded-md` | `calc(var(--radius-sm) - 2px)` |
| Avatars | Full circle | `rounded-full` | — |

**Rule: When in doubt, use `rounded-2xl`. Never use sharp corners (`rounded-none` or `rounded-sm`).**

---

## 6. Glass Morphism & Elevation

Glass is the signature Automatos visual effect. Use it on **cards, modals, panels, and floating elements**.

### Glass Card (Standard)
```css
.glass-card {
  background: hsla(var(--card) / var(--glass-card-alpha));
  backdrop-filter: blur(18px);
  border: 1px solid hsla(var(--glass-border) / var(--glass-border-alpha));
  border-radius: 1.5rem;
  box-shadow: 0 18px 45px hsla(0 0% 0% / var(--glass-shadow-alpha)),
              inset 0 1px 0 hsla(0 0% 100% / var(--card-highlight-alpha));
}
```

### Glass Card Hover
```css
.glass-card:hover {
  border-color: hsla(var(--glass-border-hover) / var(--glass-border-alpha-hover));
  box-shadow: 0 0 46px hsla(var(--primary) / var(--glass-glow-alpha)),
              0 18px 45px hsla(0 0% 0% / var(--glass-shadow-alpha-hover));
}
```

### Orange Glow (for modals and important elements)
```css
.card-glow {
  box-shadow: 0 18px 45px hsla(0 0% 0% / var(--card-shadow-alpha)),
              0 0 0 1px hsla(var(--primary) / var(--card-accent-alpha)),
              0 0 24px hsla(var(--primary) / var(--card-accent-alpha));
}
```

### Glass Tuning Variables

| Variable | Dark | Light | Purpose |
|----------|------|-------|---------|
| `--glass-card-alpha` | `0.55` | `0.86` | Card background transparency |
| `--glass-panel-alpha` | `0.92` | `0.95` | Panel background transparency |
| `--glass-border-alpha` | `0.12` | `0.18` | Border opacity |
| `--glass-border-alpha-hover` | `0.22` | `0.20` | Border opacity on hover |
| `--glass-glow-alpha` | `0.16` | `0.10` | Orange glow intensity |
| `--glass-shadow-alpha` | `0.45` | `0.10` | Drop shadow intensity |

---

## 7. Buttons

Buttons use the `Button` component from `components/ui/button.tsx` with CVA variants.

### Hierarchy (Most Important → Least Important)

| Variant | Appearance | When to Use |
|---------|-----------|-------------|
| `default` (Primary) | Solid orange bg, white text | **ONE main CTA per view.** "New agent", "Enable", "Submit" |
| `outline` (Secondary) | Orange border, glass bg, foreground text | Secondary actions. "Save Changes", "Refresh", "Export", "Discard" |
| `ghost` (Tertiary) | No border, hover highlight | Toolbar actions, less important. "Cancel", icon buttons |
| `destructive` | Solid red bg, white text | Dangerous actions only. "Delete", "Remove" |
| `link` | Underlined text | Inline navigation links |
| `secondary` | Muted bg, foreground text | Neutral actions that don't need orange |

### Size Scale

| Size | Class | Height | Radius | Usage |
|------|-------|--------|--------|-------|
| `sm` | `size="sm"` | 36px (h-9) | `rounded-xl` | Compact areas, table rows |
| `default` | (default) | 40px (h-10) | `rounded-2xl` | Standard buttons |
| `lg` | `size="lg"` | 44px (h-11) | `rounded-xl` | Hero CTAs, important actions |
| `icon` | `size="icon"` | 40x40px | `rounded-2xl` | Icon-only buttons |

### Rules
- **Maximum ONE solid orange (primary) button per view/section**
- "Save Changes" in modal headers = `outline` variant
- Secondary actions on cards = `outline` variant
- "Enable" / "Create" = `default` (primary) variant
- Always include `transition-colors` (built into the base class)
- Disabled state reduces opacity to 50%

---

## 8. Inputs & Search Bars

**Use the shared `SearchInput` component** (`components/shared/search-input.tsx`) for ALL search bars across the platform. See [Section 21: Shared Components](#21-shared-components).

### Standard Input
```tsx
// Uses rounded-2xl, glass background, orange focus ring
<Input placeholder="Enter value..." />
```
- Border: `border-border/50`
- Background: `bg-background/50` with `backdrop-blur`
- Focus: orange ring (`ring-ring`) + orange border hint (`border-primary/30`)
- Radius: `rounded-2xl`

### Search Bar (Pill Shape)
Search bars are **pill-shaped** and have a stronger orange focus state:
```tsx
// SearchInput component — pill shape with orange glow on focus
<SearchInput placeholder="Search recipes..." />
```
- Shape: `rounded-full` (full pill)
- Focus: orange border + orange glow shadow
- Icon: `Search` from Lucide React, positioned inside on the left
- All search bars across the platform MUST use this same pattern

---

## 9. Select / Dropdowns

### Trigger
- Shape: **pill-shaped** (`rounded-full`)
- Border: `border-border/50`
- Background: glass effect (`bg-background/50 backdrop-blur`)
- Focus: orange ring
- Chevron icon on right side

### Dropdown Content
- Shape: `rounded-xl` with glass background
- Border: subtle glass border
- Items: `rounded-lg` with hover highlight
- Animation: zoom-in/fade-in on open

### Rules
- ALL dropdowns/selects in the platform must be pill-shaped triggers
- Never use square or slightly-rounded select triggers
- The dropdown content panel can be slightly less rounded than the trigger

---

## 10. Tabs & Sub-Navigation

### Tab Bar Container
- Shape: `rounded-full` (full pill) — the entire tab bar is a pill
- Background: `bg-secondary/40` with `backdrop-blur` glass effect
- Border: `border-border/40`
- Padding: `p-1` internal

### Tab Trigger (Individual Tab)
- Shape: `rounded-full` (pill within the pill)
- **Active:** solid background (`bg-background`), foreground text, subtle shadow, visible border
- **Inactive:** transparent, muted text
- **Hover:** slight background highlight (`bg-background/60`)
- Font: `text-sm font-medium`
- Each tab includes an icon (from Lucide) + label text

### Rules
- All tab-bar navigation must use this pill-in-pill pattern
- The active tab should be clearly distinguishable (elevated, bordered)
- Tabs must be used for in-page navigation, not for filtering (use category pills for filtering)

---

## 11. Cards

All cards use the `Card` component which applies the `glass-card` class.

### Structure
```tsx
<Card>
  <CardHeader>
    <CardTitle>Title</CardTitle>
    <CardDescription>Subtitle text</CardDescription>
  </CardHeader>
  <CardContent>
    {/* Main content */}
  </CardContent>
  <CardFooter>
    {/* Action buttons */}
  </CardFooter>
</Card>
```

### Styling
- Background: glass effect (semi-transparent + blur)
- Border: subtle, glows orange on hover
- Radius: `rounded-2xl`
- Shadow: elevation shadow + inset highlight
- Hover: orange glow intensifies, border becomes orange-tinted
- Padding: `p-6` for header, content, footer

### Rules
- **Never create a card without using the `Card` component**
- Never override the glass-card styling with inline styles
- Card grids: `gap-6` between cards
- Cards in listings should all be the same height (use flex/grid alignment)

---

## 12. Modals / Dialogs

Modals are the **highest-elevation** element. They MUST have the strongest glass + glow effect.

### Required Styling
- Radius: `rounded-2xl` (not `sm:rounded-lg`)
- Background: glass card effect (`glass-card` class or equivalent)
- Border: orange-tinted glow (using `card-glow` effect)
- Shadow: strong drop shadow + orange glow
- Overlay: `bg-black/80` backdrop
- Top accent: subtle orange gradient line at top of modal header

### Header Pattern
```
┌─── orange accent line ──────────────────────────────┐
│  + Create New Skill                              [X] │
├──────────────────────────────────────────────────────┤
│                                                      │
│  Modal content here...                               │
│                                                      │
└──────────────────────────────────────────────────────┘
```

- Left: icon + title (two-color: white + orange), with an optional subtitle under it
- Right: any header action button(s) (`outline` variant) + close button (`ghost`, circular)
- The example is the Create New Skill dialog (Agent Management → Skills). An agent's own settings are not a modal: they are the agent's page, `/agents/<id>`, with one Save in the page head.

### Rules
- **NEVER use the stock shadcn dialog styling** — always apply glass + glow
- All modals must have `rounded-2xl`
- Close button must be circular (`rounded-full`)
- Modal max-width: `max-w-lg` (small), `max-w-2xl` (medium), `max-w-4xl` (large)

---

## 13. Page Headers

**Use the shared `PageHeader` component** (`components/shared/page-header.tsx`) for ALL page-level headers. See [Section 21: Shared Components](#21-shared-components).

Every page in the platform has a header following the **two-color pattern**.

### Pattern
```
First Word(s)  OrangeWord
Subtitle description text in muted foreground

                                    [Status] [Action] [+ Create]
```

### Rules
- Title: `text-3xl font-bold`
- First word(s): `text-foreground` (white in dark, black in light)
- Last word: `text-transparent bg-clip-text gradient-text` (orange gradient)
- Subtitle: `text-sm text-muted-foreground`
- Right side: status badges + action buttons (outline variant) + primary CTA

### Examples
- **Agent** <span style="color:orange">**Management**</span>
- **Community** <span style="color:orange">**Marketplace**</span>
- **Workflow** <span style="color:orange">**Builder**</span>
- **Knowledge** <span style="color:orange">**Bases**</span>

---

## 14. Badges & Labels

**Use the shared `StatusBadge` component for semantic status colors** (`components/shared/status-badge.tsx`). See [Section 21: Shared Components](#21-shared-components).

Badges are **always pill-shaped** (`rounded-full`).

### Variants
| Variant | Appearance | Usage |
|---------|-----------|-------|
| `default` | Orange bg, white text | Active/enabled states |
| `secondary` | Muted bg, foreground text | Neutral info, counts |
| `destructive` | Red bg, white text | Errors, failed states |
| `outline` | Border only, foreground text | Tags, categories |

### Status Badges
| Status | Color | Example |
|--------|-------|---------|
| Verified / Safe | Green (`--success`) | ✓ Verified Safe |
| Enabled | Orange (`--primary`) | Enabled |
| Pending | Yellow (`--warning`) | Pending |
| Error / Failed | Red (`--destructive`) | Failed |
| Connected | Green | ● Connected |
| Disabled | Muted | Disabled |

### Rules
- Always `rounded-full` — never square badges
- Small: `text-xs px-2.5 py-0.5`
- Always use the `Badge` component, never create custom badge styling

---

## 15. Item States

Interactive list items, category pills, and selectable grid items follow a **3-state pattern**.

### Default State
- Background: transparent or `bg-secondary/20`
- Text: `text-muted-foreground`
- Border: `border-border/30` (subtle)

### Hover State
- Background: slight lift
- Text: `text-foreground` (brighter)
- Border: `border-primary/40` (orange glow)
- Optional: subtle orange box-shadow

### Selected / Active State
- Background: `bg-primary` (solid orange)
- Text: `text-primary-foreground` (white)
- Border: `border-primary`
- Counter badges inside become `bg-primary-foreground/20` (dark on orange)

### Rules
- Transitions between states: 220ms ease
- All three states must be visually distinct
- Selected state must be obviously different from hover (solid fill vs glow)

---

## 16. Icons

### Library
**Lucide React** (`lucide-react`) — this is the ONLY icon library.

```tsx
import { Search, Settings, Plus, X, ChevronDown } from 'lucide-react';
```

### Sizes
| Context | Size | Tailwind |
|---------|------|----------|
| Inline with text | 16px | `h-4 w-4` |
| Button icon | 16px | `h-4 w-4` |
| Card header icon | 20px | `h-5 w-5` |
| Feature icon | 24px | `h-6 w-6` |
| Large decorative | 32-48px | `h-8 w-8` to `h-12 w-12` |

### Icon Colors
- Default: `text-muted-foreground` (inherits)
- Active/accent: `text-primary` (orange)
- On colored backgrounds: `text-primary-foreground` (white)
- Semantic: use `text-green-500`, `text-red-500` etc. for status only via semantic tokens

### Rules
- **NEVER import icons from other libraries** (no Font Awesome, Heroicons, etc.)
- Use `strokeWidth={2}` (Lucide default) — don't vary stroke width
- Pair icons with text labels when possible for accessibility

---

## 17. Animations & Transitions

### Standard Transition
```css
transition: all 220ms ease;
/* or specific properties */
transition: border-color 220ms ease, box-shadow 220ms ease, transform 220ms ease;
```

### Tailwind Shorthand
```tsx
className="transition-colors"    // color changes
className="transition-all"       // everything
```

### Named Animations (defined in globals.css / tailwind.config.ts)

| Animation | Duration | Usage |
|-----------|----------|-------|
| `fade-in` | 500ms | Elements appearing on page load |
| `slide-in` | 300ms | Elements sliding in from left |
| `pulse-glow` | 2s infinite | Pulsing orange glow on active items |
| `stage-pulse` | 2s infinite | Active workflow stages |
| `avatar-pulse` | 2s infinite | Active agent avatars |
| `shimmer` | 2s infinite | Progress bar loading state |

### Rules
- Standard transitions: 220ms ease
- Respect `prefers-reduced-motion` — all animations are disabled for users who prefer reduced motion
- Never add new animation keyframes without documenting them here
- Hover transitions should feel snappy (220ms), not sluggish

---

## 18. Dark Theme

Dark theme is the **primary/flagship** experience.

### Key Properties
- Background: very dark (`0 0% 6%` ≈ `#0F0F0F`)
- Cards: slightly lighter (`0 0% 8%` ≈ `#141414`)
- Text: near-white (`0 0% 98%`)
- Borders: subtle (`0 0% 15%`)
- Glass effects: more transparent card backgrounds, stronger shadows
- Orange glow: more prominent against dark surfaces

### Dark Theme Glass Tuning
- Cards are more transparent (alpha `0.55`)
- Shadows are deeper (alpha `0.45`)
- Orange glow is more visible (alpha `0.16`)
- This creates the signature "floating glass" look

---

## 19. Light Theme

Light theme must be clean, high-contrast, and clearly readable.

### Key Properties
- Background: off-white (`0 0% 97%` — NOT pure white)
- Cards: white (`0 0% 100%`)
- Text: near-black (`0 0% 10%`)
- Borders: **stronger** than dark theme (`0 0% 75%`) for clear surface separation
- Muted text: darkened (`0 0% 35%`) for WCAG AA compliance

### Light Theme Glass Tuning
- Cards are more opaque (alpha `0.86`)
- Shadows are softer (alpha `0.10`)
- Orange glow is more subtle (alpha `0.10`)
- Borders compensate — clearer line between surfaces

### Contrast Requirements (WCAG AA)
- Normal text (< 18px): minimum 4.5:1 contrast ratio
- Large text (>= 18px bold or >= 24px): minimum 3:1 contrast ratio
- Interactive elements: minimum 3:1 against adjacent colors
- **Test every component in light theme** — if it disappears or becomes unreadable, the contrast is wrong

---

## 20. Do's and Don'ts

### DO
- Use CSS variables for ALL colors
- Use the `Button`, `Card`, `Input`, `Select`, `Badge`, `Dialog` components from `components/ui/`
- Use `rounded-2xl` as the default radius
- Use `rounded-full` for pills, badges, search bars, select triggers, tabs
- Use `glass-card` for card backgrounds
- Use Lucide React for all icons
- Follow the button hierarchy (one primary CTA per view)
- Test both dark AND light themes
- Follow the two-color page header pattern

### DON'T
- Hardcode hex/rgb/rgba colors in components
- Use `rounded-sm`, `rounded-md`, or `rounded-none` (unless for very small controls)
- Create custom button styling outside the Button component
- Use icons from libraries other than Lucide React
- Build modals without glass effect + orange glow
- Use square select/dropdown triggers
- Put more than one solid orange button per view section
- Skip the focus state on interactive elements
- Use `!important` to override design system styles
- Create one-off component styles that don't match these guidelines

---

## 21. Shared Components

Six reusable shared components live in `frontend/components/shared/`. These encapsulate the most commonly repeated UI patterns across pages so that every instance is brand-consistent by default. **Always prefer these over hand-rolling the same layout.**

Import them from the barrel export:

```tsx
import {
  SearchInput,
  StatusBadge,
  PageHeader,
  StatsBar,
  FilterTabs,
  ItemCard,
} from '@/components/shared';
```

---

### 21.1 SearchInput (`search-input.tsx`)

Wraps the shadcn `Input` with a Lucide `Search` icon, optional loading spinner, and pill shape.

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `value` | `string` | — | Controlled input value |
| `onChange` | `(value: string) => void` | — | Change handler (receives the string, not the event) |
| `placeholder` | `string` | `"Search..."` | Placeholder text |
| `loading` | `boolean` | `false` | Shows a spinner in place of the search icon |
| `className` | `string` | — | Additional classes merged onto the wrapper |

**Styling**

- `pl-10 rounded-full bg-secondary/50 border-secondary focus:border-primary/50`
- Orange glow on focus (matches the search bar spec in [Section 8](#8-inputs--search-bars))
- Search icon positioned absolutely on the left (`h-4 w-4 text-muted-foreground`)

**Usage**

```tsx
<SearchInput
  value={query}
  onChange={setQuery}
  placeholder="Search agents..."
/>
```

**Rule:** Use this for ALL search bars across the platform. Do not build one-off search inputs.

---

### 21.2 StatusBadge (`status-badge.tsx`)

Semantic badge with predefined status variants that map to the design system's semantic color tokens.

**Status Variants**

| Variant | Color Token | Example Use |
|---------|-------------|-------------|
| `success` | `--success` | Completed, verified, connected |
| `active` | `--primary` | Enabled, running |
| `warning` | `--warning` | Pending, caution |
| `error` | `--destructive` | Failed, error |
| `info` | `--info` | Informational |
| `neutral` | `--muted-foreground` | Disabled, inactive |
| `purple` | `--agent` | Agent-related |
| `primary` | `--primary` | Brand accent |

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `status` | `StatusVariant` | — | One of the variants above |
| `children` | `ReactNode` | — | Badge label text |
| `dot` | `boolean` | `false` | Renders a small colored dot before the label |
| `size` | `'sm' \| 'default'` | `'default'` | Badge size |

**Usage**

```tsx
<StatusBadge status="success" dot>Connected</StatusBadge>
<StatusBadge status="error">Failed</StatusBadge>
<StatusBadge status="warning" size="sm">Pending</StatusBadge>
```

**Rule:** Use instead of manually styling `Badge` with hardcoded colors. Every status indicator should go through `StatusBadge`.

---

### 21.3 PageHeader (`page-header.tsx`)

Page-level header with the two-color title pattern (white + orange gradient on the accent word), subtitle, and an actions slot.

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `title` | `string` | — | The non-accented portion of the title (e.g. `"Agent"`) |
| `titleAccent` | `string` | — | The gradient-orange word (e.g. `"Management"`) |
| `subtitle` | `string` | — | Muted description below the title |
| `actions` | `ReactNode` | — | Right-aligned slot for buttons, badges, etc. |

**Styling**

- `h1` with `text-3xl font-bold`
- `titleAccent` rendered with `gradient-text` class (orange gradient, `bg-clip-text text-transparent`)
- Subtitle: `text-sm text-muted-foreground`
- Includes Framer Motion `fade-in` animation on mount
- Flex layout: title/subtitle on left, actions on right

**Usage**

```tsx
<PageHeader
  title="Workflow"
  titleAccent="Builder"
  subtitle="Create and manage automated workflows"
  actions={
    <>
      <Button variant="outline">Export</Button>
      <Button>+ New Workflow</Button>
    </>
  }
/>
```

**Rule:** Use on ALL page-level headers to ensure identical structure and animation.

---

### 21.4 StatsBar (`stats-bar.tsx`)

A responsive grid of stat cards (1-4 columns) with icon box, value, label, and optional change indicator.

It belongs on pages whose job is the numbers, such as Analytics. The Agents, Tools & Integrations and Knowledge Base pages have no number cards: a count that matters sits on the filter or tab it belongs to (the Roster's status pills, the Knowledge Base's Processing tab).

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `stats` | `StatItem[]` | — | Array of stat items to render |
| `loading` | `boolean` | `false` | Shows skeleton placeholders |
| `glow` | `boolean` | `true` | Enables `card-glow` on each stat card |

**StatItem Shape**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `label` | `string` | yes | Stat label (e.g. "Total Agents") |
| `value` | `string \| number` | yes | Display value |
| `change` | `string` | no | Change text (e.g. "+12% from last week") |
| `icon` | `LucideIcon` | yes | Lucide icon component |
| `iconColor` | `string` | no | Tailwind color class for the icon (e.g. `text-primary`) |

**Styling**

- Each stat card uses `glass-card card-glow`
- Icon box: `w-10 h-10 rounded-2xl` with subtle background tint
- Icons: `w-5 h-5`
- Icon colors should use semantic tokens: `text-primary`, `text-[hsl(var(--success))]`, etc.
- Grid: `grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6`

**Usage**

```tsx
<StatsBar
  stats={[
    { label: 'Total Agents', value: 24, change: '18 active', icon: Bot, iconColor: 'text-primary' },
    { label: 'Avg Success Rate', value: '92%', change: 'Across all agents', icon: CheckCircle, iconColor: 'text-[hsl(var(--success))]' },
    { label: 'Total Tokens', value: '1.2M', change: 'Last 30 days', icon: Zap, iconColor: 'text-[hsl(var(--info))]' },
    { label: 'Total Cost', value: '$41.80', change: 'Last 30 days', icon: DollarSign, iconColor: 'text-[hsl(var(--agent))]' },
  ]}
/>
```

---

### 21.5 FilterTabs (`filter-tabs.tsx`)

Wraps the shadcn `Tabs` component with consistent `TabsList` styling and a trailing slot for search/sort controls.

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `tabs` | `FilterTab[]` | — | Tab definitions |
| `value` | `string` | — | Controlled active tab value |
| `onValueChange` | `(v: string) => void` | — | Tab change handler |
| `trailing` | `ReactNode` | — | Slot rendered after the tabs (e.g. `SearchInput`, sort dropdown) |
| `children` | `ReactNode` | — | `TabsContent` panels |

**FilterTab Shape**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `value` | `string` | yes | Tab value |
| `label` | `string` | yes | Display label |
| `icon` | `LucideIcon` | no | Optional Lucide icon before the label |
| `count` | `number` | no | Optional count badge |

**Styling**

- `TabsList` uses `bg-secondary/40 backdrop-blur` with `rounded-full` (pill-in-pill pattern from [Section 10](#10-tabs--sub-navigation))
- Icons render at `h-4 w-4`, text is responsive (hidden on small screens if icon present)
- Trailing slot is right-aligned with `ml-auto`

**Re-exports:** `TabsContent` from shadcn for convenience.

**Usage**

```tsx
<FilterTabs
  tabs={[
    { value: 'all', label: 'All', icon: LayoutGrid, count: 42 },
    { value: 'active', label: 'Active', icon: Zap, count: 18 },
    { value: 'error', label: 'Errors', icon: AlertCircle, count: 2 },
  ]}
  value={activeTab}
  onValueChange={setActiveTab}
  trailing={<SearchInput value={query} onChange={setQuery} />}
>
  <TabsContent value="all">...</TabsContent>
  <TabsContent value="active">...</TabsContent>
  <TabsContent value="error">...</TabsContent>
</FilterTabs>
```

---

### 21.6 ItemCard (`item-card.tsx`)

Slot-based card for grid/list items. Enforces consistent card structure across all item listings (agents, tools, workflows, documents, etc.).

**Props**

| Prop | Type | Default | Description |
|------|------|---------|-------------|
| `icon` | `ReactNode` | — | Top-left icon or avatar |
| `title` | `ReactNode` | — | Card title |
| `subtitle` | `ReactNode` | — | Muted subtitle below title |
| `titleBadges` | `ReactNode` | — | Badges rendered inline after the title |
| `description` | `ReactNode` | — | Body description text |
| `meta` | `ReactNode` | — | Metadata row (dates, counts, etc.) |
| `actions` | `ReactNode` | — | Footer action buttons |
| `children` | `ReactNode` | — | Arbitrary extra content before actions |
| `animated` | `boolean` | `true` | Enables Framer Motion entrance animation |
| `animationDelay` | `number` | `0` | Stagger delay in seconds for grid animations |
| `onClick` | `() => void` | — | Makes the entire card clickable |

**Styling**

- Uses `glass-card card-glow` classes
- `CardHeader` with `pb-3` for tighter spacing
- `Separator` rendered before the actions slot
- Hover: orange glow intensifies (inherited from `glass-card`)
- When `onClick` is provided, card gets `cursor-pointer` and `group` class for nested hover effects

**Usage**

```tsx
<ItemCard
  icon={<RefreshCw className="h-5 w-5 text-[hsl(var(--agent))]" />}
  title="Research Agent"
  titleBadges={<StatusBadge status="success" dot size="sm">Active</StatusBadge>}
  subtitle="Agent routine"
  description="Check the overnight sources and post anything new."
  meta={<span className="text-xs text-muted-foreground">Every 1h · Last ran 12m ago</span>}
  actions={
    <>
      <Button variant="ghost" size="sm">History</Button>
      <Button variant="ghost" size="sm">Pause</Button>
    </>
  }
  animationDelay={0.1}
/>
```

The example follows the routine card (`components/activity/routine-card.tsx`). An agent itself is not edited from a card: its card opens the agent's page, `/agents/<id>`.

**Rule:** Use for all grid/list item cards to enforce consistent card structure. Do not hand-build card layouts with raw `Card` + `CardHeader` + `CardContent` when this component fits.

---

### 21.7 UI-State Primitives (`empty-state` · `loading-state` · `error-state` · `delete-confirmation`)

The four canonical UI-state surfaces (PRD-169 S2). Every focus surface uses **these** — do not hand-roll "no results" blocks, spinners, "failed to load" cards, or `window.confirm()` delete flows.

```tsx
import { EmptyState, LoadingState, ErrorState, DeleteConfirmation } from '@/components/shared'

// EMPTY — { icon, title, description, action? }
<EmptyState icon={Inbox} title="No missions yet" description="Create your first mission to get started." action={<Button>New mission</Button>} />

// LOADING — one primitive, six contexts: variant='list'|'cards'|'page'|'inline'|'spinner'
<LoadingState variant="cards" count={6} />
<LoadingState variant="spinner" label="Loading configuration…" />

// ERROR — derives its message from `error`, or pass `description`; `onRetry` renders the retry button
<ErrorState error={err} onRetry={() => refetch()} />

// DELETE — replaces window.confirm(); async-aware (closes on resolve, stays open + lets you toast on throw)
const [open, setOpen] = useState(false)
<DeleteConfirmation
  open={open}
  onOpenChange={setOpen}
  itemName="the agent “Researcher”"
  onConfirm={() => deleteMutation.mutateAsync(id)}
/>
```

**Rules:**
- **Never** use `window.confirm` / `window.location.reload()` — `DeleteConfirmation` for destructive intent; react-query `refetch()` / a `refreshKey` for "refresh data". Both are ESLint-watched focus-surface anti-patterns.
- `Skeleton` (`components/ui/skeleton.tsx`) is the loading **atom**; `LoadingState` composes it into the standard shapes. Reach for `LoadingState` first.
- Error surfaces must be honest — surface the real message, never a blank/again-blank state. Don't `catch { console.error() }` and render nothing.

---

## 22. Studio Design Language (`sh-*` / `cc-*`)

Per **D8 (studio is the future)**, the studio surfaces use two prefixed class families defined in `app/globals.css` (~165 classes — the source of truth). Until classic is fully retired (PRD-169 S1), both languages coexist; **all new surfaces use studio + the Tailwind tokens above**, never classic.

### `sh-*` — Studio shell / chrome
The persistent frame: sidebar, header, page-tabs, and the chat layout.

| Family | Principal classes | Role |
|--------|-------------------|------|
| Shell layout | `sh-shell` `sh-main` `sh-fullbleed` | Viewport-bound shell; main scrolls internally |
| Sidebar (SIDE-B, 232px) | `sh-side` `sh-brand` `sh-brand-row` `sh-toggle` `sh-ws-card` `sh-group` `sh-group-rule` `sh-item` `sh-ic` `sh-ct` `sh-footer` | Labelled studio sidebar + workspace card + nav items |
| Header (HEAD-A, editorial) | `sh-headbar` `sh-cmdk` `sh-utils` `sh-profile` `sh-av` `sh-kbd` `sh-icon-btn` | Editorial header: ⌘K, alerts, profile |
| Page tabs | `sh-tabs` `sh-tab` `sh-tab-ct` | Sub-nav under the header |
| Chat | `sh-chat-*` (`sh-chat-grid` `sh-chat-main` `sh-chat-rail` `sh-chat-thread*` `sh-chat-dag*` `sh-chat-deliverable` …) | Studio chat layout, thread rail, DAG run trace |

### `cc-*` — Command Center surface
The Command Center content surface: panels, board, calendar, schedule, roster, stats.

| Family | Principal classes | Role |
|--------|-------------------|------|
| Page scaffold | `cc-page` `cc-head` `cc-headrow` `cc-h1` `cc-eyebrow` `cc-sub` `cc-toolbar` | Editorial page header + toolbar |
| Panels | `cc-panel` `cc-panel-head` `cc-panel-empty` `cc-body` | Standard content panel + empty state |
| Board (kanban) | `cc-kb-grid` `cc-kb-col` `cc-kb-lane` `cc-kb-card` `cc-kb-head` `cc-kb-empty` | Board lanes + task cards |
| Calendar | `cc-cal-*` (`cc-cal-grid` `cc-cal-month*` `cc-cal-event` `cc-cal-nowline` `cc-cal-toolbar` …) | Week + month calendar |
| Schedule / roster | `cc-sched*` `cc-roster*` | Schedule list + agent roster |
| Stats / status | `cc-stats` `cc-sum-grid` `cc-status-pill` `cc-pill-ok` `cc-pill-info` `cc-filter-pill` `cc-seg` `cc-tabs` `cc-tab` | KPI strip, status pills, segmented controls |

**Rules:**
- Studio classes are **structure + chrome**; colour still comes from the token palette (§2) — never hardcode hex inside studio CSS.
- Used by `components/command-center/**` and `components/assignments/studio/**`. New studio screens follow the same prefix + grouping convention.

---

## 23. Canonical Terms

The product vocabulary. The UI and any agent-authored copy **must** use the left column. (Mirrors the platform `CLAUDE.md`.)

| Use | Never |
|-----|-------|
| **Playbook** | ~~Recipe~~ (legacy) |
| **Mission** | ~~Workflow~~, ~~Job~~ |
| **Task** | (canonical `BoardTask`; mission sub-tasks are `OrchestrationTask`) |
| **Deliverable** | ~~Output~~, ~~Workspace file~~, ~~Artifact~~ (user-facing) |
| **Knowledge Graph** | ~~Business Graph~~ |
| **Command Center** | ~~Activity~~ |
| **Auto** | "the assistant" — Auto is a proper noun |

---

## File Reference

| File | Purpose |
|------|---------|
| `app/globals.css` | Master stylesheet — CSS variables, glass effects, animations |
| `tailwind.config.ts` | Tailwind theme extension — colors, radius, animations |
| `components/ui/button.tsx` | Button component with CVA variants |
| `components/ui/card.tsx` | Card component with glass-card styling |
| `components/ui/dialog.tsx` | Modal/dialog component |
| `components/ui/input.tsx` | Text input component |
| `components/ui/select.tsx` | Select/dropdown component |
| `components/ui/tabs.tsx` | Tabs navigation component |
| `components/ui/badge.tsx` | Badge/label component |
| `components/theme-provider.tsx` | Dark/light theme provider |
| `components/providers.tsx` | Root providers including Clerk theme |
| `components/shared/index.ts` | Barrel export for all shared components |
| `components/shared/search-input.tsx` | SearchInput component |
| `components/shared/status-badge.tsx` | StatusBadge component |
| `components/shared/page-header.tsx` | PageHeader component |
| `components/shared/stats-bar.tsx` | StatsBar component |
| `components/shared/filter-tabs.tsx` | FilterTabs component |
| `components/shared/item-card.tsx` | ItemCard component |
| `components/shared/empty-state.tsx` | EmptyState primitive (§21.7) |
| `components/shared/loading-state.tsx` | LoadingState primitive (§21.7) |
| `components/shared/error-state.tsx` | ErrorState primitive (§21.7) |
| `components/shared/delete-confirmation.tsx` | DeleteConfirmation primitive (§21.7) |
| `app/globals.css` (studio block) | `sh-*` / `cc-*` studio classes (~165) — see §22 |

---

*Last updated: 2026-06-12 (PRD-169 — UX Consistency & Design System)*
*Maintained by: Automatos AI Platform Team*
