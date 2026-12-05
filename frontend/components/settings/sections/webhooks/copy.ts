/** PRD-293 US-409 — the words of Settings → Webhooks. */
import type { WebhookAddressOutcome } from "@/lib/settings/webhook-address";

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

/** Replace address, at the foot of the side column (owners and admins). */
export const REPLACE_TITLE = "Replace address";
export const REPLACE_LINE = "Issues a new address. The old one stops working at once. You are asked first.";
export const REPLACE_READING = "Reading what Replace would change.";
export const REPLACE_ACTION = "Replace address";
export const REPLACE_CONFIRM_TITLE = "Replace the webhook address?";
export const REPLACE_INTRO = "The old address stops working at once. Then:";
export const REPLACE_NOTHING_CONNECTED = "No connected channel receives messages at this address.";
export const REPLACE_TICK = "I understand that the old address stops working at once.";
export const REPLACE_CONFIRM = "Replace";
export const GIVEN_BY_AUTOMATOS = "given the new address by Automatos.";
export const PREVIEW_FAILED = "What Replace would change could not be read, so Replace is not offered yet.";
export const NOT_REPLACED = "The address was not replaced: the old one still works.";

/** A channel's line in the confirm: Automatos gives it the new address, or the step the person takes. */
export function channelLine(name: string, step: string | null): string {
  return `${name}: ${step ?? GIVEN_BY_AUTOMATOS}`;
}

/** A line that several channels share (two channels on one platform read alike), said once with their count. */
export function sharedLine(line: string, count: number): string {
  return `${line} (${count} channels)`;
}

/** Said when Replace was used as often as the hour allows; `minutes` is rounded up. */
export function limitedLine(minutes: number): string {
  const unit = minutes === 1 ? "minute" : "minutes";
  return `Replace has been used as often as an hour allows. You can try again in ${minutes} ${unit}.`;
}

/** After a replace: the new address, once, and what happened to each channel. */
export const RESULT_TITLE = "New address";
export const OLD_ADDRESS_STOPPED = "The old address has stopped working.";
export const NEW_ADDRESS_LINE = "Give it to anything outside Automatos that sent messages to the old one.";
export const OUTCOME_WORDS: Readonly<Record<WebhookAddressOutcome, string>> = {
  re_registered: "Given the new address",
  must_reconnect: "Needs a step from you",
  failed: "Not given the new address",
};
export const REPLACE_STANDS = "The address is still replaced where a channel's step failed.";
export const RESULT_DONE = "Done";
