/**
 * PRD-293 §4.5 — the Lucide icon each section's row draws, by the name lib/settings/sections.ts gives it.
 */
import {
  ArrowLeftRight, Bell, Brain, Cloud, CreditCard, FileText, Gauge, Image, Info, Key, KeySquare, LayoutTemplate, Mic,
  Package, Paintbrush, Palette, Puzzle, Radio, ScrollText, Share2, ShieldBan, Smartphone, Sparkles, TerminalSquare, User,
  Webhook,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'

import type { SettingsIconName } from '@/lib/settings/sections'

export const SETTINGS_ICONS: Readonly<Record<SettingsIconName, LucideIcon>> = {
  user: User,
  bell: Bell,
  smartphone: Smartphone,
  palette: Palette,
  sparkles: Sparkles,
  brain: Brain,
  package: Package,
  layout: LayoutTemplate,
  'credit-card': CreditCard,
  'arrow-left-right': ArrowLeftRight,
  radio: Radio,
  key: Key,
  mic: Mic,
  share: Share2,
  'key-square': KeySquare,
  webhook: Webhook,
  puzzle: Puzzle,
  'file-text': FileText,
  gauge: Gauge,
  'scroll-text': ScrollText,
  'shield-ban': ShieldBan,
  image: Image,
  terminal: TerminalSquare,
  cloud: Cloud,
  info: Info,
  paintbrush: Paintbrush,
}
