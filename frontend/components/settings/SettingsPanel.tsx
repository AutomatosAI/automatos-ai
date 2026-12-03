'use client'

import Link from 'next/link'
import { Settings, Key, KeySquare, Webhook, KeyRound, Radio, Brain, Puzzle, Bell, UserCircle, ArrowRight, TerminalSquare, Share2, Palette, Smartphone, CreditCard, Mic, Cloud, Package } from 'lucide-react'
import { CredentialsTab } from './CredentialsTab'
import SystemSettingsTab from './SystemSettingsTab'
import SystemLLMSettingsTab from './SystemLLMSettingsTab'
import WebhooksSettingsTab from './WebhooksSettingsTab'
import { ChannelsSettingsTab } from './ChannelsSettingsTab'
import { ApiKeyManager } from './ApiKeyManager'
import { WidgetSdkTab } from './WidgetSdkTab'
import { NotificationsSettingsTab } from './NotificationsSettingsTab'
import { SessionModeTab } from './SessionModeTab'
import { WorkspaceSocialsCard } from './WorkspaceSocialsCard'
import { WorkspaceVoiceLiveCard } from './WorkspaceVoiceLiveCard'
import { AppearanceTab } from './themes/appearance-tab'
import { ModulesTab } from './modules/modules-tab'
import { PhonesDevicesTab } from './phones-devices/phones-devices-tab'
import { BillingTab } from './billing/billing-tab'
import { AutomatosCloudPanel, useHasAutomatosCloudTab } from './automatos-cloud-panel'
import { WhatAutoDependsOn } from './what-auto-depends-on'
import { ProactiveAutoSection } from './proactive-auto/proactive-auto-section'
import { ModelsTab } from './models/models-tab'
import { useSettingsTab } from './use-settings-tab'
import { useSystemRole } from '@/contexts/role-context'
import { isLocal } from '@/lib/auth-edition'
import { PageHeader, FilterTabs, TabsContent } from '@/components/shared'

/**
 * PRD-233 S6/S7 — the settings tabs that exist in the local edition. Profile is
 * local-only here (saas profiles live under Clerk's own surface); Webhooks and
 * Widget SDK are hosted-edition surfaces — inbound webhooks need a public URL,
 * the widget embed needs the hosted loader — so they are hidden by this
 * explicit list, never by role (the local operator is super_admin by design).
 *
 * Channels IS local (2026-09-17): outbound delivery never needed a public URL,
 * and Telegram's inbound path long-polls from inside the orchestrator, so a
 * local install can run a Telegram bot — and answer agent questions from it
 * (PRD-225) — with no tunnel. Webhook-only platforms say so on their card.
 *
 * Socials (PRD-251B US-B106) is the WORKSPACE switch, in both editions: the
 * platform master stays under System Settings (super-admin).
 *
 * Voice is the workspace's own Auto Live switch, in both editions: the platform's
 * setup (Retell credentials, the platform-wide on/off) stays under System Settings → Voice
 * (super-admin); this tab only shows and flips `workspace.settings.voice_live.enabled`.
 *
 * Appearance (PRD-261 A-07d) holds Themes, in both editions: installing a private theme is
 * on by default in the local edition (THEMES_PRIVATE_UPLOAD=auto).
 *
 * Phones & devices (PRD-266 US-005c) is in both editions: the device list everywhere, pairing
 * only on a local install in paired mode.
 *
 * API keys and Models are two different things. API keys are the workspace's own keys for
 * the widget (public) and for a product's backend (server); they are hosted-only, like the Widget
 * SDK they used to sit under. Models (PRD-287 §4.5, the Model keys tab before it) holds the
 * workspace's model-provider keys, its default model and every model it can see, in both editions;
 * the readiness fix "Add a key" links to `?tab=models`, and an old `?tab=model-keys` link lands there
 * (./use-settings-tab.ts).
 *
 * Billing (PRD-265 US-011) is hosted-only — the local edition never meters — so it is not in
 * this list. The open tab is read from and written to `?tab=` (./use-settings-tab.ts).
 *
 * Modules (PRD-288 US-106, D21) lists every module the install knows, in every edition: a workspace manager
 * switches one on or off for this workspace.
 *
 * Automatos Cloud (PRD-270 US-270-05b) shows only where this install syncs with Automatos Cloud (the local
 * edition, or an enterprise install whose operator switched it on, PRD-277 US-704), and only for owners and
 * admins while the Sync is on (./automatos-cloud-panel.tsx `useHasAutomatosCloudTab`).
 */
export const LOCAL_EDITION_SETTINGS_TABS: ReadonlySet<string> = new Set([
  'profile',
  'system-settings',
  'orchestrator',
  'models',
  'credentials',
  'channels',
  'notifications',
  'voice',  // the workspace's own Auto Live switch (Settings → Voice → Auto Live)
  'socials',  // PRD-251B US-B106 — the workspace's own Socials switch
  'session-mode',  // PRD-234 S4 — local only: the CLI host lane
  'appearance',  // PRD-261 A-07d — Themes: install, opt in, choose
  'modules',  // PRD-288 US-106 — the install's modules, switched on per workspace
  'phones-devices',  // PRD-266 US-005c — the device list; pairing in paired mode
  'automatos-cloud',  // PRD-270 US-270-05b — Sync with Automatos Cloud (owners and admins)
])

export function SettingsPanel() {
  const { isAdmin } = useSystemRole()
  const hasCloudTab = useHasAutomatosCloudTab()

  const allTabs = [
    ...(isLocal ? [{ value: 'profile', label: 'Profile', icon: UserCircle }] : []),
    ...(isLocal ? [{ value: 'session-mode', label: 'Session mode', icon: TerminalSquare }] : []),
    ...(isAdmin ? [{ value: 'system-settings', label: 'System Settings', icon: Settings }] : []),
    { value: 'orchestrator', label: 'Orchestrator', icon: Brain },
    { value: 'webhooks', label: 'Webhooks', icon: Webhook },
    { value: 'api-keys', label: 'API keys', icon: KeySquare },
    { value: 'models', label: 'Models', icon: KeyRound },
    { value: 'billing', label: 'Billing', icon: CreditCard },
    { value: 'credentials', label: 'Credentials', icon: Key },
    { value: 'channels', label: 'Channels', icon: Radio },
    { value: 'notifications', label: 'Notifications', icon: Bell },
    { value: 'phones-devices', label: 'Phones & devices', icon: Smartphone },
    { value: 'voice', label: 'Voice', icon: Mic },
    { value: 'socials', label: 'Socials', icon: Share2 },
    { value: 'appearance', label: 'Appearance', icon: Palette },
    { value: 'automatos-cloud', label: 'Automatos Cloud', icon: Cloud },  // useHasAutomatosCloudTab decides
    { value: 'modules', label: 'Modules', icon: Package },
    { value: 'widget-sdk', label: 'Widget SDK', icon: Puzzle },
  ]
  const tabs = (isLocal ? allTabs.filter((tab) => LOCAL_EDITION_SETTINGS_TABS.has(tab.value)) : allTabs)
    .filter((tab) => tab.value !== 'automatos-cloud' || hasCloudTab)
  const [activeTab, setActiveTab] = useSettingsTab(tabs, isAdmin ? 'system-settings' : 'orchestrator')

  return (
    <div className="space-y-6">
      <div>
        <PageHeader
          title="System"
          titleAccent="Settings"
          eyebrow="Workspace · configuration"
          lede="Defaults that apply across every agent, mission, and routing decision. Workspace inherits to teams; teams to individuals."
        />
      </div>

      <FilterTabs
        tabs={tabs}
        value={activeTab}
        onValueChange={setActiveTab}
      >
        {/* PRD-233 S6: local edition — the operator's profile lives at /settings/profile */}
        {isLocal && (
          <TabsContent value="profile">
            <Link
              href="/settings/profile"
              className="glass-card flex items-center justify-between rounded-2xl border border-border p-6 transition-colors hover:bg-secondary/40"
            >
              <div className="flex items-center gap-4">
                <div className="flex h-12 w-12 items-center justify-center rounded-full bg-primary/15">
                  <UserCircle className="h-6 w-6 text-primary" />
                </div>
                <div>
                  <p className="text-base font-semibold text-foreground">Your profile</p>
                  <p className="text-sm text-muted-foreground">
                    Name, username and avatar for this instance&apos;s operator. Auto greets you by the name you set here.
                  </p>
                </div>
              </div>
              <ArrowRight className="h-5 w-5 text-muted-foreground" />
            </Link>
          </TabsContent>
        )}

        {/* System Settings Tab — Admin only */}
        {isAdmin && (
          <TabsContent value="system-settings">
            <SystemSettingsTab />
          </TabsContent>
        )}

        {/* PRD-54/55: Orchestrator Tab (self-loading) */}
        {/* PRD-234 S4: local edition — session mode (CLI host) status + pairing */}
        {isLocal && (
          <TabsContent value="session-mode">
            <SessionModeTab />
          </TabsContent>
        )}

        {/* PRD-268 US-W05: what Auto depends on, above the orchestrator's settings */}
        <TabsContent value="orchestrator">
          <div className="space-y-6">
            <WhatAutoDependsOn />
            <ProactiveAutoSection />
            <SystemLLMSettingsTab />
          </div>
        </TabsContent>

        {/* Webhooks Tab */}
        <TabsContent value="webhooks">
          <WebhooksSettingsTab />
        </TabsContent>

        {/* The workspace's API keys: public (the widget) and server (a product's backend), hosted only */}
        <TabsContent value="api-keys">
          <ApiKeyManager />
        </TabsContent>

        {/* PRD-287 §4.5: Models — the header, the default model, the providers and their keys, all models */}
        <TabsContent value="models">
          <ModelsTab />
        </TabsContent>

        {/* PRD-265 US-011: Billing — plan, credits, checkout and the ledger (hosted edition only) */}
        <TabsContent value="billing">
          <BillingTab />
        </TabsContent>

        {/* PRD-18: Credentials Management Tab */}
        <TabsContent value="credentials">
          <CredentialsTab />
        </TabsContent>

        {/* PRD-55: Channels Tab */}
        <TabsContent value="channels">
          <ChannelsSettingsTab />
        </TabsContent>

        {/* PRD-128: Notification Preferences */}
        <TabsContent value="notifications">
          <NotificationsSettingsTab />
        </TabsContent>

        {/* PRD-266 US-005c: Phones & devices — the device list, Revoke, and pairing in paired mode */}
        <TabsContent value="phones-devices">
          <PhonesDevicesTab />
        </TabsContent>

        {/* The workspace's own Auto Live switch (the platform's setup is under System Settings → Voice) */}
        <TabsContent value="voice">
          <WorkspaceVoiceLiveCard />
        </TabsContent>

        {/* PRD-251B US-B106: the workspace's own Socials switch (the master is under System Settings) */}
        <TabsContent value="socials">
          <WorkspaceSocialsCard />
        </TabsContent>

        {/* PRD-261 A-07d: Appearance › Themes — install, opt in, choose; the workspace's theme settings */}
        <TabsContent value="appearance">
          <AppearanceTab />
        </TabsContent>

        <TabsContent value="modules">
          <ModulesTab isSystemAdmin={isAdmin} />
        </TabsContent>

        {/* PRD-270 US-270-05b: Automatos Cloud — the URL in use, the last Sync, Sync now (local, owners and admins) */}
        {hasCloudTab && (
          <TabsContent value="automatos-cloud">
            <AutomatosCloudPanel />
          </TabsContent>
        )}

        {/* PRD-008-A: Widget SDK — sites, behaviour, callback (the widget's key is under API keys) */}
        <TabsContent value="widget-sdk">
          <WidgetSdkTab />
        </TabsContent>
      </FilterTabs>
    </div>
  )
}


