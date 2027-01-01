
'use client'

import { ClerkProvider } from '@clerk/nextjs'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MotionConfig } from 'framer-motion'
import { useTheme } from 'next-themes'
import { useState } from 'react'
import { ThemeProvider } from './theme-provider'
import { WorkspaceProvider } from './workspace-provider'
import { ClerkApiClientProvider } from './clerk-api-client-provider'
import { LocalAuthProvider } from './local-auth-provider'
import { RoleProvider } from '../contexts/role-context'
import { UiStyleProvider } from '../contexts/ui-style-context'
import type { UiStyle } from '@/lib/ui-style'
import type { ThemeTone } from '@/lib/theme-host/boot'
import type { ThemeEntry } from '@/lib/theme-host/registry-types'
import { Toaster } from './ui/sonner'
import { GlobalSearchHost } from './global-search-host'
import { ChooseInstallProvider } from './settings/themes/choose-install'
import { ThemeHostProvider } from './theme-host/theme-host-provider'
import { ThemeLookRuntime } from './theme-host/theme-look-runtime'
import { StudioLookPainter } from './theme-host/studio-look-painter'
import { StudioLookMotion } from './theme-host/studio-look-motion'
import { BriefOnOpen } from './proactive/brief-on-open'
import { MenuLoader } from './layout/menu-loader'
import { PageTitle } from './layout/page-title'
import { DashboardEntriesLoader } from './layout/nav-sub-entries/dashboard-entries-loader'
import { isSaaS } from '@/lib/auth-edition'
import { isEnterprise } from '@/lib/edition-name'
import { ResumeAfterSignIn } from './auth/resume-after-sign-in'
import { EnterpriseSessionProvider } from './enterprise/enterprise-session-provider'

// PRD-244 W0: the `?theme=studio-preview` URL flag is gone — Studio is a
// picker entry like any other theme (D1a); the default stays `system` until
// the Wave-4 pass is signed (D1b).

const CLERK_SHARED_VARIABLES = {
  fontFamily: 'system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif',
  borderRadius: '0.5rem', // Studio uses 6-10px corners
}

const CLERK_LIGHT_VARIABLES = {
  ...CLERK_SHARED_VARIABLES,
  colorPrimary: '#1a1814',         // near-black — positive primary
  colorTextOnPrimaryBackground: '#fbf8f1',
  colorBackground: '#ffffff',      // white paper card
  colorText: '#1a1814',            // warm ink
  colorInputBackground: '#fbf8f1', // cream surface
  colorInputText: '#1a1814',
  colorTextSecondary: '#5a5448',   // muted ink
  colorNeutral: '#1a1814',
  colorDanger: '#a63a17',          // burnt orange — consequence (--destructive: 15 76% 37%)
}

// Matches `.studio.dark` tokens in app/globals.css:L290-L308.
const CLERK_DARK_VARIABLES = {
  ...CLERK_SHARED_VARIABLES,
  colorPrimary: '#f0e8db',         // cream CTA on dark ink (--primary: 38 40% 90%)
  colorTextOnPrimaryBackground: '#1a1714',
  colorBackground: '#221f1c',      // dark paper card (--card: 30 10% 12%)
  colorText: '#f0e8db',            // cream text (--foreground: 38 40% 90%)
  colorInputBackground: '#1a1714', // ink ground (--background: 30 12% 9%)
  colorInputText: '#f0e8db',
  colorTextSecondary: '#b0a38d',   // muted cream (--muted-foreground: 38 18% 62%)
  colorNeutral: '#f0e8db',
  colorDanger: '#ea6d43',          // lifted burnt orange (--destructive: 15 80% 59%)
}

const CLERK_ELEMENTS = {
  card: 'border border-border bg-card',
  headerTitle: 'text-foreground',
  headerSubtitle: 'text-muted-foreground',
  socialButtonsBlockButton:
    'bg-card hover:bg-secondary text-foreground border border-border rounded-md',
  socialButtonsProviderIcon__github: 'dark:invert',
  dividerLine: 'bg-border',
  dividerText: 'text-muted-foreground',
  formFieldLabel: 'text-foreground',
  formFieldInput:
    'bg-background border border-border text-foreground placeholder:text-muted-foreground rounded-md',
  formButtonPrimary:
    'bg-primary hover:bg-primary/90 text-primary-foreground rounded-md',
  footer: 'bg-card bg-none border-t border-border',
  footerAction: 'bg-transparent',
  footerActionText: 'text-muted-foreground',
  footerActionLink: 'text-primary hover:text-primary/80',
}

// PRD-175 (F008): the auth boundary is edition-conditional and is the ONLY thing
// that differs between editions — everything below it (RoleProvider,
// WorkspaceProvider, children) is identical. In `saas` the boundary is Clerk +
// ClerkApiClientProvider (the real token getter); in `local` it is LocalAuthProvider
// (a no-op token getter over the same seam), and NO Clerk symbol executes.
// PRD-277 US-501: in `enterprise` it is EnterpriseSessionProvider (the API's session cookie, who
// the person is from the API), and again NO Clerk symbol executes.
export function AuthBoundary({ children }: { children: React.ReactNode }) {
  // Default to dark before client hydration to match ThemeProvider defaultTheme="dark".
  const { resolvedTheme } = useTheme()
  const variables = resolvedTheme === 'light' ? CLERK_LIGHT_VARIABLES : CLERK_DARK_VARIABLES

  if (isEnterprise) {
    return <EnterpriseSessionProvider>{children}</EnterpriseSessionProvider>
  }
  if (!isSaaS) {
    return <LocalAuthProvider>{children}</LocalAuthProvider>
  }
  return (
    <ClerkProvider
      signInFallbackRedirectUrl="/"
      signUpFallbackRedirectUrl="/"
      // Clerk theming — Studio-aligned and synced with next-themes light/dark mode.
      appearance={{
        baseTheme: undefined,
        variables,
        elements: CLERK_ELEMENTS,
        layout: {
          logoImageUrl: '/brand/automatos-mark-hi.png',
        },
      }}
    >
      <ClerkApiClientProvider>{children}</ClerkApiClientProvider>
    </ClerkProvider>
  )
}

interface ProvidersProps {
  children: React.ReactNode
  /** PRD-244 D1: the Style axis, read from its cookie by app/layout.tsx. */
  initialUiStyle?: UiStyle
  /** PRD-260 K4, PRD-261 A-03: the boot's tone (a theme whose tone follows its look), forced from the first paint. */
  initialTone?: ThemeTone
  /** PRD-261 W-A6b: an installed theme's registry entry, from its boot (lib/theme-host/installed-entry.ts); null otherwise. */
  initialTheme?: ThemeEntry | null
}

export function Providers({ children, initialUiStyle, initialTone, initialTheme = null }: ProvidersProps) {
  // PRD-260 K4, PRD-261 A-13c: under a theme whose tone follows its look, the look's ground
  // sets the tone (the look runtime hands it up). forcedTheme forces it without overwriting
  // the user's stored tone, which returns when they leave the theme; it starts from the
  // server's tone cookie, so next-themes' script forces it before paint. Forced at every
  // width: the look runtime paints <html> below the theme's minWidth too, and Studio's
  // semantic tokens and dark: classes must match its ground there.
  const [lookTone, setLookTone] = useState<ThemeTone | undefined>(initialTone)
  const [queryClient] = useState(() => new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 60 * 1000, // 1 minute
        retry: 1,
      },
    },
  }))

  return (
    <ThemeProvider
      attribute="class"
      defaultTheme="dark"
      enableSystem
      themes={['light', 'dark']}
      storageKey="automatos-theme"
      disableTransitionOnChange
      forcedTheme={lookTone}
    >
      <AuthBoundary>
        {/* framer-motion ignores the reader's motion preference unless asked: "user" skips its transform
            and layout animations when they want reduced motion, as globals.css does for CSS motion. */}
        <MotionConfig reducedMotion="user">
        <RoleProvider>
          <UiStyleProvider initialStyle={initialUiStyle} installedTheme={initialTheme}>
          <QueryClientProvider client={queryClient}>
            <WorkspaceProvider>
              {/* PRD-261 A-07d: one chooser for installed themes, around every page (Settings, the
                  Marketplace, the header's theme menu) and ⌘K, so a private version's opt-in
                  dialog opens from any of them before the choice is stored. */}
              <ChooseInstallProvider>
                {/* PRD-222: a new workspace lands directly in the conversation
                    where Auto opens (OnboardingOpener) — no first-login modal or
                    guided tour (both retired in W2·S5). */}
                <ThemeHostProvider>
                  {/* PRD-261 A-13c: the active theme's look runtime, at every width, switched on only
                      while the theme declares looks (Classic and Studio get none); it stays mounted
                      either way, so a style switched in place never remounts the page (M69).
                      PRD-260 F5: looks are the signed-in user's in this workspace, so it sits inside
                      the WorkspaceProvider. */}
                  {/* PRD-301 US-204: Studio's own look on <html>, only while the style is exactly Studio;
                      always mounted, renders nothing. */}
                  <StudioLookPainter />
                  <ThemeLookRuntime onToneChange={setLookTone}>
                    <StudioLookMotion>{children}</StudioLookMotion>
                  </ThemeLookRuntime>
                </ThemeHostProvider>
                <GlobalSearchHost />
              </ChooseInstallProvider>
              {/* PRD-268 US-W02: the day's brief, opened once per local date when a signed-in workspace loads. */}
              <BriefOnOpen />
              {/* PRD-288 §9.4: the menu core serves, loaded once into the store every menu reads. */}
              <MenuLoader />
              {/* PRD-300: the saved dashboards, as the side menu's sub-entries under Dashboards. */}
              <DashboardEntriesLoader />
              {/* PRD-315 8.1: the browser tab says the page's name, as that menu has it. */}
              <PageTitle />
              <Toaster position="top-right" richColors closeButton />
              <ResumeAfterSignIn />
            </WorkspaceProvider>
          </QueryClientProvider>
          </UiStyleProvider>
        </RoleProvider>
        </MotionConfig>
      </AuthBoundary>
    </ThemeProvider>
  )
}
