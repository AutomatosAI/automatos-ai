# PRD-301: Studio's own look: colours, fonts, shape, density and motion, set for the workspace and by each person, on the web and on the phone

**Status:** Written 12 Dec 2026. Nothing is built. D1 to D4 in §7 are the owner's, given on 12 Dec 2026 as answers to multiple-choice questions. D5 to D20 are the author's and stand unless the owner changes them.

**Follows:** PRD-260 and PRD-261 (themes, looks and the look runtime), PRD-268 K13 (status colours never take the accent), PRD-293 (Settings: one list of sections, the section frame, the read-only rule). It reuses the look runtime's colour work (`frontend/lib/look-kit`), the looks table (`theme_looks`), the workspace theme settings (`theme_workspace_settings`), the root layout's first paint, and the phone's theme contract (`GET /api/themes/mobile/...`, the phone's `followStudio`).

---

## 1. Introduction

Every installed theme with looks (Play, HUD) lets a person make it theirs: pick a ground, an accent, a type style, and save the result. Studio, the core design that most workspaces run, has nothing of the kind. Under Studio, *Make it yours* (`/looks`) shows a note that says "This style has no look to edit" and sends people to install a theme.

This PRD gives Studio a look of its own:

- **Colours.** Accent, background, surface, text and border, for Light and for Dark.
- **Fonts.** Body, headings and code, from a bundled list, plus heading weight and letter case.
- **Shape.** Corner radius, border width and shadow.
- **Density and motion.** Compact, standard or roomy spacing; full, reduced or no motion.

Five rules:

- **Two layers.** A workspace owner or admin sets the **workspace look**: the brand everyone starts from. Each person can change their own **personal look** on top. A manager can lock colours, fonts or shape so nobody changes them.
- **Start from a preset, then change anything.** A preset is a full set of values. Picking one and changing a control marks it *Edited*. Colours are any hex value, fonts are any font on the list.
- **Never unreadable.** Every colour pair is held to WCAG AA by the look runtime's existing contrast code. A pick that fails is shown failing with the fix offered, and it is never saved failing.
- **Web and phone.** The same look paints every Studio page and Automatos Go's Studio style.
- **Nothing changes until someone changes it.** The default preset, *Studio*, is today's Studio exactly. A workspace with no look sees no change, token for token.

Classic is untouched. An installed theme keeps its own looks: this look applies while the style is Studio.

---

## 2. What exists today

Paths are under `frontend/` unless they start with `orchestrator/`. Facts were read at core `286fec43a` (12 Dec 2026).

### 2.1 The look runtime, and Studio's place in it

- `lib/look-kit/` is the look runtime's colour model. `types.ts` defines a `LookCatalogue` (grounds, accents, type styles, shells, lights, an error colour, a glow range) and a look's `LookPicks`. `studio-tokens.ts` turns a catalogue entry into **Studio's own tokens** (`--background`, `--foreground`, `--card`, `--primary`, `--border`, `--ring` and the rest, as `H S% L%` triplets), so every Studio page paints under a theme's look with no change to the page. It already derives the faded text, hover border and tint steps, makes the consequence colour readable on the ground, and keeps the status tokens on Studio's own Light or Dark values (PRD-268 K13).
- `lib/look-kit/contrast.ts` holds the WCAG maths: `contrastRatio`, `readableOn`, `readableOnAll`, `mixHex`, `AA_TEXT = 4.5`, `AA_NON_TEXT = 3`, `READABLE_TARGET = 4.8`.
- `lib/theme-host/looks/` runs a theme's looks: storage per signed-in user and workspace (`storage.ts`), the server copy through `GET/PUT /api/themes/looks/{themeId}` (`server.ts`), a pure reducer (`state.ts`), painting on `<html>` (`paint.ts`), and a tone cookie so the first paint has the right Light or Dark (`tone-cookie.ts`).
- `components/theme-host/theme-look-runtime.tsx`: "Classic, Studio and a theme without looks get no look runtime: no scope, no storage read, no look on `<html>`."
- `app/looks/page.tsx` renders the active theme's `lookEditor@1` slot; under Studio it renders `NoLookEditorNote` with `LOOKS_NOTE` ("This style has no look to edit. Choose a theme with looks in the Appearance menu to make it yours.").

### 2.2 How a theme's looks are kept

- `theme_looks` (`orchestrator/core/models/themes.py` `ThemeLook`): one row per (workspace, user, theme id), unique on the three, with `looks` (the saved list) and `active` (JSON). `user_id` is not nullable.
- `orchestrator/services/themes/looks.py`: a look is held to the installed package's `looks/schema.json` (`automatos-look-schema/v1`: `choice` and `number` knobs only, no colour kind). `resolve_look_source` answers 404 for a theme id with no install in the workspace. A read fits an old look to the current schema and never rewrites the row. `MAX_SAVED_LOOKS = 100`.
- `theme_workspace_settings` (`ThemeWorkspaceSettings`) holds the workspace's theme settings (`members_may_choose` and others), read by `GET /api/themes/settings` (member) and written by `PUT /api/themes/settings` (`workspace:manage` plus step-up), `orchestrator/api/themes_settings.py`.
- `GET /api/themes/active` answers "their choice, else the workspace default, else Studio" (`orchestrator/api/themes_install.py:127`).

### 2.3 Studio's tokens

- `app/globals.css` sets Studio Light under `.studio` (:165) and Studio Dark under `.studio.dark` (:290): colours as HSL triplets, `--radius: 8px` (:173), and aliases written pre-wrapped (`--paper`, `--fg-2`, `--border-2` and others).
- `tailwind.config.ts` reads colours as `hsl(var(--x))`. Radius is a token: `lg: var(--radius)`, `md: calc(var(--radius) - 2px)`, `sm: calc(var(--radius) - 4px)` (:44-46). **Border width, shadow and spacing are not tokens**: Tailwind's fixed scale is used. The four glow shadows at :149-160 are written in `hsla(var(--primary) …)`.
- Fonts: `app/core-fonts.ts` loads Geist, Geist Mono and Newsreader with `next/font/local` from `app/fonts/core/` and binds them to `--font-*` variables on `<html>`. `.studio` sets body, heading (`h1`, `h2`, `.font-serif`, `[data-studio-serif]`) and mono faces from those variables (`globals.css` :357-380). Six other `font-family` rules in `globals.css` name a font directly instead of a variable. Tailwind's own `fontFamily` lists name fonts directly (:22-36).
- Motion: `globals.css` has one `prefers-reduced-motion` block (:3362).
- How clean Studio's components are: across the 54 non-test files under a `studio` path in `components/`, three hex colours appear, in two files. Across all of `components/`, nine fixed radii (`rounded-[Npx]`) and 58 Tailwind shadow classes appear.

### 2.4 Settings

- `lib/settings/sections.ts` lists every section, with its group, who reads and who changes it (`YOURS`, `MANAGED`, `MANAGERS_ONLY`, `OPERATORS`). Today: You › **Theme** ("How Automatos looks for you in this workspace": the person's choice among installed themes, `components/settings/sections/theme/`) and Workspace › **Themes** (installs, updates and the workspace default, `components/settings/sections/themes/`). The old `?tab=appearance` already redirects to one or the other.

### 2.5 First paint

- `app/layout.tsx` reads the style cookie and resolves the style's boot (`lib/theme-host/boot.ts`). For an installed theme it fetches the boot from the backend with the user's session within 300 ms, else falls back to the base boot (`boot-server.ts`). The boot carries the `<html>` classes, a prepaint table and the tone, so the first paint is the right one.

### 2.6 The phone

- Automatos Go follows the web: `src/styles/themes/follow.ts` (`followStudio`) paints the phone's own built-in style for Play, HUD, Arcade and Candy, paints another theme's phone colours over the Studio layout when that theme has a `mobile` block, and **paints plain Studio for `studio`**.
- A theme's phone colours come from `GET /api/themes/mobile/{install_id}` (`orchestrator/api/themes_mobile.py`): Studio token names only (`MOBILE_TOKEN_NAMES`, 24 tokens, `lib/theme-host/mobile-manifest.ts`), fonts by role (`sans`, `serif`, `mono`), measured against `MOBILE_CONTRAST_PAIRS` at `MOBILE_AA_TEXT = 4.5` and `MOBILE_AA_UI = 3`. Python derives the same colours as the web (`orchestrator/services/themes/mobile_tokens.py`), held to the TypeScript by a shared case file.
- Go bundles twelve font families, all under the SIL Open Font License 1.1 (`assets/fonts/SOURCES.md`): Bricolage Grotesque, Chakra Petch, Fredoka, Geist, Geist Mono, Instrument Serif, Newsreader, Nunito, Outfit, Pixelify Sans, Press Start 2P, Rajdhani. Static faces only. Core bundles three of them (Geist, Geist Mono, Newsreader).

---

## 3. Goals and non-goals

### Goals

1. A workspace owner or admin sets the workspace's Studio look in Settings, and every member sees it on every Studio page and in Go.
2. A member changes their own look on top, in the controls the workspace has not locked.
3. Every look is readable: no text pair under AA 4.5, no control or border that has to be seen under 3.
4. The look is on the first paint, with no flash of default Studio.
5. With no look set anywhere, Studio is exactly what it is today.

### Non-goals

- Classic. It takes no look (D4).
- A theme's own looks. Play, HUD and every installed theme keep their looks and their own editor at `/looks`.
- Layout. A look changes how Studio is painted, never what is on a page or where.
- A new theme package format. Studio's look is core's own format; `automatos-look-schema/v1` is unchanged (D6).
- Uploaded fonts. The font list is bundled in both the web app and Go (D11).

---

## 4. Design

### 4.1 What a look holds

A Studio look is data, checked by core's own format `automatos-studio-look/v1`:

| Group | Field | Values |
|---|---|---|
| **Colours** | `light.accent`, `light.background`, `light.surface`, `light.text`, `light.border` | `#rrggbb` |
| | `dark.accent`, `dark.background`, `dark.surface`, `dark.text`, `dark.border` | `#rrggbb` |
| **Fonts** | `fonts.body` | a font id from the list (§4.6) |
| | `fonts.heading` | a font id from the list |
| | `fonts.code` | a mono font id from the list |
| | `fonts.headingWeight` | 400, 500, 600, 700 (only the weights the font ships, §4.6) |
| | `fonts.headingCase` | `as-written`, `uppercase`, `small-caps` |
| **Shape** | `shape.radius` | 0 to 24 px, whole |
| | `shape.borderWidth` | 0, 1, 2 or 3 px |
| | `shape.shadow` | `none`, `soft`, `raised`, `offset` |
| **Density** | `density` | `compact`, `standard`, `roomy` |
| **Motion** | `motion` | `full`, `reduced`, `off` |

Plus a header: `schema` and `preset` (the preset it started from). *Edited* is worked out by comparing with that preset, never stored.

Everything else is derived: muted text, the secondary fill, hover borders, the ring, the tints and every alias in `globals.css`. The browser derives them with `studio-tokens.ts` and stores them beside the ten colours (`colours.tokens`, per tone), so the server and the phone paint them without a second copy of that code. The server checks them (§4.5). Derivation is `studio-tokens.ts`'s, so a Studio look paints exactly the way a theme's look already paints Studio (§4.4). The consequence colour (`--destructive`, `--accent`) and the status colours stay Studio's own, made readable on the ground, as they are under every theme (PRD-268 K13). A brand colour never paints an error.

**Light and Dark.** A look carries both. Which one shows is still the person's Light/Dark choice. Picking colours for one tone offers *Make the other tone from this one*, which derives the other with the runtime's mixing and then checks it like any pick.

### 4.2 Presets

Presets are core's contract data (`orchestrator/services/themes/data/studio_presets.json`, beside `core-pages.json`), served by the routes and never edited or deleted. Each is a full look in both tones:

| Preset | Character |
|---|---|
| **Studio** | Today's Studio: cream paper and ink, Newsreader headings, 8 px corners, hairline borders. The default. Its colours are `null` (Studio's own, painted by `globals.css` as today); changing one starts from Studio's base colours and derives from there. |
| **Plain** | White and near-black, one blue accent, Geist throughout, 6 px corners, no shadows. |
| **Soft** | Low-contrast grounds, pastel accent, rounded body type, 16 px corners, soft raised surfaces. |
| **Sharp** | High contrast, square corners, 2 px borders, hard offset shadows. |
| **Report** | Serif headings, thin rules, a quiet navy accent, no shadows. |
| **Compact** | Studio's colours, compact density, reduced motion: made for long tables. |

The exact values are fixed in Wave 1 against the contrast check (§4.5). The names and the list are the author's (D10).

### 4.3 Two layers and the locks

The look a person sees is resolved on the server, field by field:

1. **Studio's default**: the *Studio* preset.
2. **The workspace look**, when a manager set one: a full look.
3. **The person's look**, when they set one: **only what they changed**, never a full copy. Fonts and shape are kept field by field; colours are kept as one group (all ten with their tokens), because the derived tokens depend on all of them together. When the workspace look changes later, everything the person did not touch follows it.

A manager can **lock** any of three groups: Colours, Fonts, Shape. A locked group ignores the person's fields for it: they are kept, not deleted, and come back if the lock comes off. **Density and Motion are always the person's** and cannot be locked: they are about how a person reads and moves, not the brand (D8).

Who may do what:

| | Workspace look and locks | Personal look |
|---|---|---|
| Owner, admin (`workspace:manage`) | change | change (within the locks, which bind them too) |
| Editor, viewer | read | change |
| Local edition | the operator is the owner | the operator |

**Reset** in the personal look clears the person's fields (back to the workspace look). **Reset to preset** in the workspace look clears the manager's changes back to the preset it started from.

### 4.4 How the look paints the web

- **Colours.** `lib/look-kit/studio-look.ts` turns a Studio look into a one-entry `LookCatalogue` per tone (one ground from background, surface, text and border; one accent, its ink chosen for AA) and calls the existing `lookToStudioTokens`. No second token writer is built.
- **New tokens** for what is not a token yet, written on `<html>` under `.studio` only:
  - `--look-font-body`, `--look-font-heading`, `--look-font-code`, `--look-heading-weight`, `--look-heading-case`. The `.studio` font rules (`globals.css` :357-380) read them with today's variable as the fallback. The six direct `font-family` rules in `globals.css` move to the same variables.
  - `--radius` already is one.
  - `--look-border-width`: `tailwind.config.ts` `borderWidth.DEFAULT` reads it (1 px when unset, today's value).
  - `--look-shadow-sm`, `--look-shadow`, `--look-shadow-md`, `--look-shadow-lg`: `boxShadow` in `tailwind.config.ts` reads them (today's Tailwind shadows when unset). `offset` is a hard shadow in the text colour with no blur.
  - `--look-space`: a multiplier (0.85, 1, 1.15) applied to the padding and height of the shared controls and rows (`components/ui/` buttons, inputs, selects, table rows, cards), not to page layout (D9).
  - `data-look-motion` on `<html>`: `reduced` applies the same rules as the `prefers-reduced-motion` block, `off` also stops the looping animations. The browser's own reduced-motion setting still wins over `full`.
- **Scope.** Every new variable is set only while the style is Studio. Classic never gets one, and an installed theme's look runtime keeps painting its own looks as it does today.
- **First paint.** The Studio boot (`lib/theme-host/boot.ts`) gains the resolved look. The root layout fetches `GET /api/themes/studio-look/resolved` with the user's session under the same 300 ms rule the installed-theme boot uses. In time, the server renders the token values in a `<style>` element before `<body>`. If it misses the 300 ms, the page paints from a cookie copy of the last resolved look's tokens, written by the one cookie writer (`lib/cookies.ts`) and capped at 3 KB. With no cookie, it paints default Studio and repaints on load. There is no flash in the common case, and never a wrong person's look: the cookie names the scope (user and workspace) as the look runtime's keys do.
- **A pick shows at once.** While editing, the editor paints the draft on a preview region only (§4.7). Saving repaints the page.

### 4.5 Never unreadable

The editor runs the check in TypeScript as you pick. The server runs it again on every write, in Python, on the tokens it is sent (D7): the base tokens must be the colours they claim to come from (`--background` is the background, `--foreground` the text, `--card` the surface, `--border` the border), only Studio's token names are accepted, and every pair below is measured with `mobile_tokens.py`'s `relative_luminance`. So the server never paints a token it did not check.

For each tone it measures the derived tokens:

- **Text (4.5):** text on background, text on surface, faded text on both, button text on the accent, and every pair in `MOBILE_CONTRAST_PAIRS`.
- **Seen, not read (3):** the accent on the background (a selected tab, a focus ring) and the ring.
- **Borders are not measured.** Studio's own hairlines are 1.3:1 (Light) and 1.5:1 (Dark) on their page; a 3:1 rule would refuse Studio itself.

When a pick fails, the editor shows the failing pair with its ratio and offers **Fix**: the nearest colour along the same hue that passes (`readableOn`). The draft can be kept open while it fails, but Save stays off and says why. The server refuses a failing look with 422 naming the field (`light.text`) and the pair. A preset always passes: a test holds every preset to the check.

A personal look is checked **resolved**, layered on the workspace look, so a person's text colour that passes on their own background but fails on the workspace's is refused.

### 4.6 Fonts

One list, `orchestrator/services/themes/data/studio_fonts.json` (contract data beside `core-pages.json`), served to the web and the phone. Each entry has an id, a name, a role (`text` or `mono`), the weights shipped, and the licence (all OFL 1.1).

v1, from the families Go already bundles (no new phone downloads except one):

| Role | Fonts |
|---|---|
| Body or heading | Geist, Newsreader, Instrument Serif, Bricolage Grotesque, Outfit, Nunito, Fredoka, Rajdhani, Chakra Petch |
| Code | Geist Mono, JetBrains Mono (new to both apps) |

Pixelify Sans and Press Start 2P stay out: they are display faces for Arcade, unreadable as body text (D11).

The web loads a picked font from `app/fonts/studio/` with `next/font/local`, `preload: false`, so a workspace on default Studio downloads nothing new. `headingWeight` offers only the weights both apps ship for that font; a font change that drops the chosen weight moves it to the nearest one shipped, and the editor says so.

### 4.7 The editor

**Where.** Two Settings sections, added to `lib/settings/sections.ts`:

- You › **Look** (`look`, `YOURS`): "How Studio looks for you: colours, fonts, shape, density and motion."
- Workspace › **Workspace look** (`workspace-look`, `MANAGED`): "The look every member starts from, and what they may change."

Editors and viewers see Workspace look read-only (PRD-293 D29). Under an installed theme, You › Look says the active theme has its own looks and links to *Make it yours*. Under Studio, `/looks` opens You › Look instead of the note.

**Layout** (both sections, using PRD-293's `SectionFrame`, columns and Save bar):

- **Head:** "Based on *Soft*", an *Edited* mark when it differs, and *Reset* (personal) or *Reset to preset* (workspace).
- **Presets:** a row of cards, each a small sample of its colours, corners and type. Picking one replaces the draft. In You › Look the first card is **Workspace look**.
- **Groups**, each a collapsible card: Colours (a Light/Dark switch, five colour fields with a picker and hex entry, the contrast results inline), Fonts, Shape, Density and motion. In Workspace look each of Colours, Fonts and Shape carries a **Lock** switch. In You › Look a locked group is drawn read-only with "Set by your workspace".
- **Preview:** the side column draws real Studio components under the draft, in a scoped region: a card with an agent's name, chips and buttons, a short table with status chips, a form row, a chat bubble pair. A Light/Dark switch shows both tones. The preview is the real components, not pictures, so it cannot drift from the app.
- **Save** stores the draft. The page repaints, and the phone follows on its next theme read.

The editor's copy goes in the section's `copy.ts`. Its components are new files under `components/settings/sections/look/`, each under 400 lines.

### 4.8 Storage and routes

- **Workspace look:** two nullable JSON columns on `theme_workspace_settings`: `studio_look` (a full look, or null for default Studio) and `studio_look_locks` (`{"colours": bool, "fonts": bool, "shape": bool}`). One migration, adding columns only (D12).
- **Personal look:** a `theme_looks` row under the reserved theme id `automatos/studio`. `active` holds the person's changed fields, and `looks` holds their saved named looks (full looks, up to `MAX_SAVED_LOOKS`), so *save this look as…* works as it does for a theme. Only the Studio look routes below read and write that row: `GET/PUT /api/themes/looks/{themeId}` keeps answering 404 for it, so a theme's schema can never write over it. No package can take the id: reading a package refuses `automatos/studio` (`RESERVED_THEME_ID`), which covers import, submit, publish and cloud sync (D13).

Routes (all listed in `orchestrator/reports/route-manifest.json`, plain `def`, workspace from the request context):

| Route | Who | What |
|---|---|---|
| `GET /api/themes/studio-look` | member | the workspace look, the locks, the person's fields, their saved looks, the presets, the font list |
| `GET /api/themes/studio-look/resolved` | member, paired phone | the resolved look and its derived tokens per tone, for the first paint and the phone |
| `PUT /api/themes/studio-look/mine` | member | replace the person's fields and saved looks; 422 on a failing check |
| `PUT /api/themes/studio-look/workspace` | `workspace:manage` | replace the workspace look and the locks; 422 on a failing check |

Every write logs the workspace, the user and the fields changed. Today no theme settings write is audited beyond the log; a record for workspace look changes is not part of this PRD unless the owner asks for one.

### 4.9 The phone

- `GET /api/themes/studio-look/resolved` answers in the shape the phone already reads for a theme's colours: `tokens.light` and `tokens.dark` over `MOBILE_TOKEN_NAMES`, `fonts` by role as font ids from the list, plus `shape`, `density` and `motion`. Its `Cache-Control` is `private, no-store`, as for `GET /api/themes/mobile/…`.
- Discovery gains the capability `studio_look`. Go asks for the resolved look only when the server lists it, so an older server keeps plain Studio on the phone.
- In Go (its own pull request in its own repository): `followStudio` paints the resolved look over its Studio style when the web's choice is `studio`, as it already does for a theme with phone colours (D-THEMES). The radius, border width and shadow map onto Go's existing `radii.ts` and edge tokens; density onto its control sizes; motion onto its existing reduce-motion path; fonts onto the families it bundles, plus JetBrains Mono.
- Go is not a web view: it paints from data only, as Apple requires. No code and no CSS goes to the phone.

---

## 5. User stories and waves

The core work of all four waves is one branch and one pull request, a commit per story (the owner's rule: one PR per piece of work). Go's part is one pull request in its own repository. Each story ships with the tests that prove it.

### Wave 1 — The look as data (backend and the shared check)

- **US-101** `automatos-studio-look/v1`: the validator in Python (`orchestrator/services/themes/studio_look.py`) and TypeScript (`frontend/lib/look-kit/studio-look-schema.ts`), one case file, a parity test.
- **US-102** The server's check of a look's tokens (§4.5), and the TypeScript derivation and check the editor runs. *Studio*'s colours are `null`, Studio's own: nothing is painted, so `globals.css` is untouched. A test holds that.
- **US-103** Presets and the font list as data files. Every preset passes US-102.
- **US-104** Storage: the migration (two columns; the two head pins moved), the reserved `automatos/studio` id, the publish refusal.
- **US-105** The four routes, with the layering of §4.3, the locks, the 422s and the audit line. Tests for tenant isolation, a viewer's refused workspace write, a lock ignoring a person's fields without deleting them, and the resolved check.

### Wave 2 — The web paints it

- **US-201** `studio-look.ts`: a Studio look as a `LookCatalogue` through `lookToStudioTokens`.
- **US-202** The new tokens: fonts, border width, shadows, density, motion. Tailwind reads them, and `globals.css` routes its direct `font-family` rules through them. A test proves no token is set outside `.studio`.
- **US-203** The font files in `app/fonts/studio/`, loaded only when picked; licences beside them.
- **US-204** First paint: the Studio boot carries the resolved look, the 300 ms rule, the scoped cookie copy.
- **US-205** A visual check: Home, Agents, an agent page, Command Center, Settings and chat under each preset in both tones, looked at in a browser and listed in the pull request with what was seen. Core has no screenshot tests today; adding them would mean a new dependency (§6).

### Wave 3 — The editor

- **US-301** You › Look and Workspace › Workspace look in the section list; `/looks` under Studio opens You › Look.
- **US-302** Presets row, the groups, the colour fields with the inline check and Fix, the locks.
- **US-303** The live preview from real components, Light and Dark.
- **US-304** Save, Reset, Reset to preset, *Save as…* for named looks, the read-only states.

### Wave 4 — The phone

- **US-401** Core: the `studio_look` discovery capability and the phone shape of `resolved`.
- **US-402** Go (its own repository and pull request): follow the resolved look under Studio; fonts, radii, edges, density and motion mapped; JetBrains Mono bundled.

---

## 6. Changes that need the maintainer's yes

AGENTS.md asks for an issue first on:

- **The migration** adds two nullable columns to `theme_workspace_settings`. It alters no existing data.
- **New font files** in the web app (nine families, OFL 1.1) and one in Go (JetBrains Mono). They are font files, not code dependencies.

---

## 7. Decisions

**The owner's (12 Dec 2026):**

- **D1** Two layers: a workspace look set by owners and admins, and a personal look on top, unless locked.
- **D2** Presets plus free picks: any colour, any listed font, held to AA by the existing contrast code.
- **D3** v1 has all four groups: colours, fonts, shape, density and motion.
- **D4** It reaches Studio on the web and Automatos Go. Classic is untouched.

**The author's (stand unless the owner changes them):**

- **D5** Studio's look applies only while the style is Studio. An installed theme keeps its own looks.
- **D6** Studio's look is core's own format, not a theme `looks/schema.json`. That format has no colour knob, and adding one would change the package contract the kit vendors.
- **D7** The browser derives the tokens (one copy of the derivation, `studio-tokens.ts`); the server checks the tokens it is sent: base tokens bound to the colours, names limited to Studio's, every pair at AA. The server never trusts a client's verdict, and no Python copy of the derivation is needed.
- **D8** Density and motion are always the person's and cannot be locked (accessibility).
- **D9** Density changes shared controls and rows only, not page layout, so no page breaks at *compact*.
- **D10** Six presets, named for their character (§4.2). Names and values may change before Wave 1 merges.
- **D11** v1 fonts are the families Go already bundles that read as text, plus JetBrains Mono. Display faces stay out.
- **D12** The workspace look lives on `theme_workspace_settings`, not a new table.
- **D13** The personal look reuses `theme_looks` under the reserved id `automatos/studio`, keeping the same scope, 100-look cap and saved-looks list.
- **D14** A personal look stores only what changed, so it follows later workspace changes. Colours are one group (all ten and their tokens); fonts and shape are field by field.
- **D15** A lock keeps the person's fields, and they return when it lifts.
- **D16** The workspace look write needs `workspace:manage` without step-up. A look is not a security setting. (Theme installs and the default theme keep their step-up.)
- **D17** A failing look is never saved: Save is off in the editor and the server answers 422.
- **D18** First paint: the server render within 300 ms, else a scoped cookie copy, else default Studio.
- **D19** The preview draws the real components in a scoped region, never pictures.
- **D20** The Settings sections are You › Look and Workspace › Workspace look; You › Theme and Workspace › Themes stay as they are.

---

## 8. How we will know it worked

- With no look set, or on the *Studio* preset, no colour token is painted (US-102's test), and the pages in US-205 look as they do today.
- A manager sets a workspace look. A member signed in on another browser and on Go sees it on the next load, with no flash on the web.
- A member's change shows only to them. A manager's lock on Colours makes it disappear for them, and lifting the lock brings it back.
- No preset and no saved look fails the AA check, and the server refuses a crafted failing body.
- Every Studio page reads the look: a search for direct colours, font names and fixed radii in Studio's components finds none outside the token files (a CI check in Wave 2).

---

## 9. Not checked

- How many Studio pages set spacing or shadows through their own classes rather than the shared controls. The 58 shadow classes counted are across all of `components/`, Classic included, and were not sorted. Wave 2 sorts them.
- Which weights Go bundles for each family (static faces only). §4.6's weight rule depends on it.
- Whether Go's `radii.ts` and edge tokens take a value per install or only at build. If only at build, US-402 makes them read at run time.
- The cookie size of a resolved look's tokens in both tones. The 3 KB cap is an estimate.
