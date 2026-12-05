/**
 * PRD-293 US-407 — clearer labels for the fields of credential types whose stored schema has terse names. They are
 * laid over the type's own field at draw time; the stored types are not touched.
 */
import type { CredentialFieldDefinition } from '@/lib/api/credentials'

interface FieldOverride {
  readonly displayName?: string
  readonly description?: string
  readonly placeholder?: string
}

const SUBDOMAIN_HELP = 'Just the subdomain: for your-shop.myshopify.com, enter your-shop. No https:// and no .myshopify.com.'

const OVERRIDES: Readonly<Record<string, Readonly<Record<string, FieldOverride>>>> = {
  shopifyAccessTokenApi: {
    shopSubdomain: { displayName: 'Shop Subdomain', description: SUBDOMAIN_HELP, placeholder: 'your-shop' },
    accessToken: {
      displayName: 'Partner App Client ID  (or Admin API Token shpat_…)',
      description:
        'From your Shopify Partner Dashboard → Apps → your app → Configuration → Client ID. '
        + 'If you already have a per-store Admin API token (shpat_…) from a Custom App, paste that here instead.',
    },
    appSecretKey: {
      displayName: 'Partner App Client Secret  (leave blank if using shpat_)',
      description:
        'From the same Configuration screen, next to Client ID (shpss_…). Needed with Partner App credentials so the '
        + 'install can finish. Leave blank if you pasted an shpat_ token above.',
    },
  },
  shopifyOAuth2Api: {
    shopSubdomain: { displayName: 'Shop Subdomain', description: SUBDOMAIN_HELP, placeholder: 'your-shop' },
    clientId: {
      displayName: 'Partner App Client ID',
      description: 'From your Shopify Partner Dashboard → Apps → your app → Configuration → Client ID.',
    },
    clientSecret: {
      displayName: 'Partner App Client Secret',
      description: 'From the same Configuration screen, next to Client ID. Treat it as a password.',
    },
  },
}

export function withOverride(typeName: string | undefined, field: CredentialFieldDefinition): CredentialFieldDefinition {
  const over = typeName ? OVERRIDES[typeName]?.[field.name] : undefined
  if (!over) return field
  return {
    ...field,
    displayName: over.displayName ?? field.displayName,
    description: over.description ?? field.description,
    placeholder: over.placeholder ?? field.placeholder,
  }
}
