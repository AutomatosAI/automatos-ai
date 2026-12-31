/**
 * The provider pages a setup card may link to, compared whole: the `deep_link_url` of each manifest in
 * `orchestrator/core/credentials/connection_specs.py`. A card whose link is not here is dropped from the chat, so
 * adding a manifest there means adding its page here; `lib/chat/__tests__/setup-page-urls.test.ts` fails until it is.
 */
export const SETUP_PAGE_URLS: ReadonlySet<string> = new Set([
  'https://app.docker.com/settings/personal-access-tokens',
  'https://console.aws.amazon.com/amplify/home',
  'https://console.firebase.google.com/',
  'https://dash.cloudflare.com/profile/api-tokens',
  'https://github.com/settings/apps',
  'https://id.atlassian.com/manage-profile/security/api-tokens',
])
