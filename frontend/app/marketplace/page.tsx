/**
 * PRD-270 US-270-08a — /marketplace, a server component.
 *
 * Public on SaaS (the middleware lists the exact path); the local edition serves every route.
 * The client switch decides what renders: a member sees today's page, a signed-out visitor the
 * read-only storefront.
 *
 * US-270-10 (K23): its metadata is a Marketplace link's share card, read server-side from the
 * public routes (lib/marketplace/share-card-read.ts), with the item's one canonical URL.
 *
 * PRD-286 Wave 2 (D1): the Applications tab moved to Tools & Integrations. An old link
 * (`?tab=tools`, `&item=<slug>`) is sent there before anything renders: `/tools`, or
 * `/tools?app=<slug>`. A member lands on the page; on SaaS a signed-out visitor is asked to sign in
 * by the middleware (`/tools` is not public) and comes back to it: `auth.protect()` sends them to
 * `/sign-in?redirect_url=<the /tools URL>`, and Clerk takes that `redirect_url` ahead of the sign-in
 * page's legacy `redirectUrl="/"` and the provider's fallback `/`. Only a force redirect URL would
 * beat it, and none is set (retired-applications-link.test.ts pins both).
 *
 * PRD-287 (D4): the LLMs tab moved to Settings → Models, by the same rule. An old link
 * (`?tab=llms`, `&item=<key>`) goes to `/settings?tab=models`, or `/settings?tab=models&model=<key>`.
 * `/settings` is not public either, so a signed-out visitor on SaaS signs in and comes back to it
 * (retired-llms-link.test.ts).
 */
import type { Metadata } from 'next'
import { headers } from 'next/headers'
import { redirect } from 'next/navigation'

import { retiredTabTarget } from '@/components/marketplace/category-tabs'
import { MarketplacePage } from '@/components/marketplace/public/marketplace-page'
import { ITEM_PARAM, TAB_PARAM } from '@/lib/marketplace/return-after-sign-in'
import { marketplaceMetadata } from '@/lib/marketplace/share-card-read'
import type { PageSearchParams } from '@/lib/marketplace/share-card-read'

interface MarketplacePageProps {
  searchParams: Promise<PageSearchParams>
}

export async function generateMetadata({ searchParams }: MarketplacePageProps): Promise<Metadata> {
  return marketplaceMetadata(await searchParams, await headers())
}

function firstOf(value: string | string[] | undefined): string | undefined {
  return Array.isArray(value) ? value[0] : value
}

export default async function Page({ searchParams }: MarketplacePageProps) {
  const params = await searchParams
  const moved = retiredTabTarget(firstOf(params[TAB_PARAM]), firstOf(params[ITEM_PARAM]))
  if (moved) redirect(moved)
  return <MarketplacePage />
}
