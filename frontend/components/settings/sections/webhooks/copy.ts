/** PRD-293 US-409 — the words of Settings → Webhooks. */

export const ADDRESS_TITLE = "Workspace webhook";
export const ADDRESS_LINE =
  "Send any message to this address. Automatos routes it to the right agent by your routing rules.";
export const ADDRESS_LABEL = "Address";
export const ADDRESS_HELP = "Anyone with this address can send this workspace messages: share it only with services you trust.";

/** Shown in place of the address when the server leaves it out: it is given to owners and admins only. */
export const WEBHOOK_ADDRESS_HIDDEN_TEXT = "Only this workspace's owners and admins can see its webhook address.";

export const COPY_ADDRESS = "Copy the address";
export const ADDRESS_COPIED = "Address copied";
/** How long the copy button shows its tick after a copy. */
export const COPIED_SHOWN_MS = 2_000;

export const EXAMPLE_LABEL = "Example request";
export const EXAMPLE_METHOD = "POST";
export const EXAMPLE_CONTENT_TYPE = "Content-Type: application/json";
export const EXAMPLE_BODY = '{\n  "message": "Check my latest emails"\n}';
export const FIELDS_INTRO = "The webhook accepts any JSON body. Common fields:";

/** The body's common fields: the field names, then what they do. */
export const COMMON_FIELDS: readonly { readonly names: readonly string[]; readonly does: string }[] = [
  { names: ["message", "text", "content"], does: "The message to route" },
  { names: ["agent_id"], does: "Send it to one agent" },
  { names: ["source", "channel"], does: "Facts your routing rules can match" },
];

export const PLAYBOOKS_TITLE = "Playbook Webhooks";
export const PLAYBOOKS_LINE =
  'Each playbook with a "Triggered" execution type gets its own webhook address. Configure triggers on individual playbooks to get task-specific webhooks.';
export const PLAYBOOKS_LINK = "Go to Playbooks";
export const PLAYBOOKS_HREF = "/assignments?tab=playbooks";

/** The side column. */
export const CHANNELS_TITLE = "Chat apps";
export const CHANNELS_LINE = "To connect WhatsApp, Telegram, Slack, Discord and other chat apps, use Channels.";
export const CHANNELS_LINK = "Open Channels";

/** What keeps working while the workspace could not be read. */
export const FAILED_DETAIL = "The webhook address keeps working as it is.";
