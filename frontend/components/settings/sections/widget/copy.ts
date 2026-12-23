/**
 * PRD-293 US-409 — the words of Settings → Widget: the sites the chat widget runs on, and for an open site its
 * cart-idle pop-up, its callback handoff, the callback test, the catalog and order syncs and its Shopify store.
 */
import type { SiteStatus, SiteType } from '@/lib/sites/types'

/** What keeps working while the sites could not be read. */
export const FAILED_DETAIL =
  'The widget keeps running on your sites as it is. If this goes on, sign out and back in: your session may have ended.'

// The list of sites
export const SITES_TITLE = 'Sites'
export const SITES_LINE = 'The stores and pages the widget runs on. Open one to set what the widget does there.'
export const NO_SITES =
  'No sites yet. Install the Automatos app on a Shopify store and your first site appears here by itself.'
export const NO_SITES_NEXT = 'Cart-idle, Callback and Sync can be set once a site exists.'
export const OPEN = 'Open'
export const BACK_TO_SITES = 'Sites'
/** The site an address names is not among this workspace's sites. */
export const SITE_NOT_FOUND = 'That site is not among this workspace’s sites.'

export const TYPE_LABEL: Readonly<Record<SiteType, string>> = {
  shopify: 'Shopify',
  wix: 'Wix',
  woocommerce: 'WooCommerce',
  custom: 'Custom embed',
}

export const STATUS_WORD: Readonly<Record<SiteStatus, string>> = {
  active: 'Active',
  paused: 'Paused',
  disconnected: 'Disconnected',
  error: 'Error',
}

// The widget's key
export const KEY_TITLE = 'Widget key'
export const KEY_LINE = 'The widget’s public key is under'
export const KEY_LINK = 'Settings → API keys'

// Cart-idle
export const CART_IDLE_AREA = 'Cart-idle'
export const CART_IDLE_TITLE = 'Cart-idle'
export const CART_IDLE_LINE = 'Pop the widget when a shopper has items in the cart but goes idle.'
export const CART_IDLE_SWITCH = 'Cart-idle pop-up'
export const IDLE_LABEL = 'Idle threshold (seconds)'
export const GREETING_LABEL = 'Greeting'
export const GREETING_HELP = 'What the widget says when it pops up.'
export const GREETING_PROBLEM = 'The greeting can’t be empty.'

export function idleHelp(min: number, max: number): string {
  return `Between ${min} and ${max} seconds.`
}

export function idleProblem(min: number, max: number): string {
  return `The idle threshold must be between ${min} and ${max} seconds.`
}

export function noCartEvents(type: string): string {
  return `This site type (${type}) doesn’t expose cart events, so cart-idle isn’t available. Connect a Shopify storefront to enable it.`
}

// Callback
export const CALLBACK_AREA = 'Callback'
export const CALLBACK_TITLE = 'Callback'
export const CALLBACK_LINE =
  'When a customer asks to be called back, route the request to a channel your team already monitors.'
export const CALLBACK_SWITCH = 'Callback handoff'
export const SEND_TO = 'Send to'
export const SEND_TO_OFF = 'Off — accept but don’t deliver'
export const SEND_TO_WEBHOOK = 'Webhook URL'
export const NOT_CONNECTED_SUFFIX = ' — not connected'

export const CHOICE_HELP: Readonly<Record<string, string>> = {
  off: 'Submissions are recorded but no message is sent. Useful for staging.',
  telegram: 'Routed to your Telegram bot — uses the chat captured when you /start-ed it.',
  slack: 'Routed to your Slack workspace (channel below, or the workspace default).',
  whatsapp: 'Routed via your connected WhatsApp channel.',
  webhook: 'POSTed as JSON to your URL. Same shape as heartbeat webhooks.',
}

export function noChannel(platform: string): string {
  return `No ${platform} channel in this workspace.`
}
export const CONNECT_ONE = 'Connect one under Settings → Channels'
export const CONNECT_FIRST = ' first.'

export function channelInState(platform: string, state: string): string {
  return `${platform} channel is currently ${state}. Saving is fine: Send test says exactly what fails if it is not running.`
}
export const ACTIVATE_IT = 'Activate under Settings → Channels'

export const CHANNELS_FAILED = 'The workspace’s channels did not load, so a chat channel can’t be chosen now.'

export const SLACK_CHANNEL_LABEL = 'Slack channel ID (optional)'
export const SLACK_CHANNEL_PLACEHOLDER = 'C01ABCDEF — leave blank to use workspace default'
export const TELEGRAM_CHAT_LABEL = 'Telegram chat ID'
export const TELEGRAM_CHAT_PLACEHOLDER = 'e.g. 31973919 or -1001234567890'
export const TELEGRAM_CHAT_HELP =
  'Personal chat: send /start to your bot from Telegram; the bot’s /getUpdates answer has your chat id. ' +
  'Group or channel: invite the bot, then read the chat id from https://api.telegram.org/bot<TOKEN>/getUpdates. ' +
  'Leave blank only if the bot has already captured a default chat for this workspace.'
export const WEBHOOK_LABEL = 'Webhook URL'
export const WEBHOOK_PLACEHOLDER = 'https://hooks.slack.com/... or any endpoint'
export const WEBHOOK_PROBLEM = 'The webhook URL must start with http:// or https://.'

// The callback test
export const TEST_TITLE = 'Test the callback'
export const TEST_LINE = 'Fires a dummy callback through the saved destination.'
export const SEND_TEST = 'Send test'
export const SENDING_TEST = 'Sending test…'
export const TEST_SAVE_FIRST = 'Save your changes first, then send a test.'
export const TEST_TURN_ON = 'Turn the callback handoff on before testing.'
export const TEST_PICK_DESTINATION = 'Pick a destination before testing.'
export const TEST_NOT_SENT = 'The test was not sent. Try again in a moment.'
export const TEST_NOTHING_TRIED = 'No destinations were attempted.'
export const DELIVERED = 'Delivered'
export const NOT_DELIVERED = 'Not delivered'

export function testDispatched(requestId: string): string {
  return `Test dispatched — request id ${requestId}`
}

// The syncs
export const SYNC_TITLE = 'Catalog sync'
export const SYNC_LINE =
  'Pulls your product catalog into the workspace Knowledge Graph so the agent answers product questions from real data instead of guessing. Webhooks keep it fresh; sync by hand after a bulk import.'
export const SYNC_STATE: Readonly<Record<string, string>> = {
  complete: 'Synced',
  running: 'Running',
  error: 'Error',
  never_synced: 'Never synced',
}
export const SYNC_STATUS_FAILED = 'The sync status did not load.'
export const SYNC_NOT_STARTED = 'The sync did not start. Try again in a moment.'
export const SYNC_PREVIOUS_FAILED = 'Previous sync failed.'
export const SYNC_STUCK = 'Previous sync didn’t finish cleanly. You can re-run it now.'
export const LAST_DURATION = 'Last sync duration'

export const CATALOG_TITLE = 'Shopify catalog'
export const CATALOG_LOADING = 'Loading sync status…'
export const CATALOG_NEVER = 'The catalog hasn’t been synced yet. Sync now builds the Knowledge Graph for this store.'
export const CATALOG_NODES = 'Products + variants indexed'
export const CATALOG_EDGES = 'Relations'
export const CATALOG_SYNC = 'Sync now'
export const CATALOG_SYNCING = 'Syncing 1,000+ products… (~45s)'
export const CATALOG_NOTE =
  'The sync pulls every product, variant, metafield and collection from Shopify in one Bulk Operation. Webhooks keep the graph fresh between manual syncs.'

export const ORDERS_TITLE = 'Order patterns'
export const ORDERS_LINE =
  'Adds frequently-bought-together relationships between products by analysing your order history. Only product IDs are read: no customer data, email, address or phone touches the graph.'
export const ORDERS_WINDOW = 'Analyse orders from the last…'
export const ORDERS_LOADING = 'Loading status…'
export const ORDERS_NEVER =
  'Orders haven’t been synced yet. Sync orders builds customer co-purchase patterns. Sync the catalog first if you haven’t.'
export const ORDERS_EDGES = 'FBT relations added'
export const ORDERS_COUNT = 'Orders analysed'
export const ORDERS_WINDOW_FACT = 'Window'
export const ORDERS_SYNC = 'Sync orders'
export const ORDERS_SYNCING = 'Analysing orders… (1-2 min)'
export const ORDERS_NOTE =
  'GDPR-safe by design: only product IDs and order counts touch the graph. Customer records stay in Shopify as the system of record.'

/** The order windows offered; 0 days is every order. */
export const ORDER_WINDOWS: readonly { readonly days: number; readonly label: string; readonly hint: string }[] = [
  { days: 90, label: '90 days', hint: 'Last quarter' },
  { days: 180, label: '180 days', hint: 'Last 6 months' },
  { days: 365, label: '1 year', hint: 'Last 12 months' },
  { days: 0, label: 'All time', hint: 'Every order ever' },
]

export function windowDaysWords(days: number): string {
  return `${days} days`
}

// The Shopify store
export const STORE_TITLE = 'Shopify store'
export const STORE_DOMAIN = 'Domain'
export const OPEN_THEME_EDITOR = 'Open theme editor'
export const OPEN_SHOPIFY_ADMIN = 'Open Shopify admin'
export const CAPABILITIES = 'Capabilities'
export const YES = 'Yes'
export const NO = 'No'

export const CAPABILITY_LABEL: Readonly<Record<string, string>> = {
  has_cart: 'Cart events',
  has_catalog: 'Product catalog',
  has_volume_discounts: 'Volume discounts',
  has_customer_records: 'Customer records',
  has_working_hours_source: 'Working hours source',
  supports_theme_override: 'Theme override',
}
