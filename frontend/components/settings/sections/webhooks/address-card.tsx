"use client";

/**
 * PRD-293 US-409 — the workspace's own webhook address on Settings → Webhooks, as `GET /api/workspaces/current`
 * answers it: the server sends the address to the workspace's owners and admins only, and leaves it out for every
 * other role, so the card shows it when it is there and otherwise says who can see it. With the address: copy it,
 * an example request and the body's common fields. A reader sees the address as text, with no copy button.
 */
import { useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";

import { OUTLINE_BUTTON } from "@/components/settings/parts/chips";
import { SettingRow } from "@/components/settings/parts/setting-row";
import { SettingsCard } from "@/components/settings/parts/settings-card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import {
  ADDRESS_COPIED, ADDRESS_HELP, ADDRESS_LABEL, ADDRESS_LINE, ADDRESS_TITLE, COMMON_FIELDS, COPIED_SHOWN_MS,
  COPY_ADDRESS, EXAMPLE_BODY, EXAMPLE_CONTENT_TYPE, EXAMPLE_LABEL, EXAMPLE_METHOD, FIELDS_INTRO,
  WEBHOOK_ADDRESS_HIDDEN_TEXT,
} from "./copy";

/** Copies the address; shows a tick for a moment. A page opened over plain http on a LAN has no clipboard. */
function CopyButton({ text }: { readonly text: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current !== null) clearTimeout(timer.current); }, []);
  const copy = async () => {
    if (!navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch (error) {
      console.error("[settings/webhooks] the address was not copied", error);
      return;
    }
    setCopied(true);
    timer.current = setTimeout(() => setCopied(false), COPIED_SHOWN_MS);
  };
  return (
    <Button
      type="button" variant="outline" size="icon" className={cn(OUTLINE_BUTTON, "w-[34px] shrink-0 px-0")}
      aria-label={copied ? ADDRESS_COPIED : COPY_ADDRESS} onClick={() => { void copy(); }}
    >
      {copied ? <Check className="h-4 w-4 text-success" aria-hidden="true" /> : <Copy className="h-4 w-4" aria-hidden="true" />}
    </Button>
  );
}

function ExampleRequest({ address }: { readonly address: string }) {
  return (
    <div className="flex flex-col gap-3" data-testid="webhook-example">
      <p className="m-0 text-[12.5px] font-medium text-muted-foreground">{EXAMPLE_LABEL}</p>
      <pre className="m-0 whitespace-pre-wrap break-all rounded-lg bg-secondary p-4 font-mono text-xs text-muted-foreground">
        <span className="font-semibold text-foreground">{EXAMPLE_METHOD}</span> {address}{"\n"}{EXAMPLE_CONTENT_TYPE}{"\n\n"}{EXAMPLE_BODY}
      </pre>
      <div className="text-[12.5px] leading-normal text-muted-foreground">
        <p className="m-0">{FIELDS_INTRO}</p>
        <ul className="m-0 mt-1 list-disc pl-5">
          {COMMON_FIELDS.map((field) => (
            <li key={field.does}>
              {field.names.map((name, at) => (
                <span key={name}>{at > 0 && " / "}<code className="font-mono text-xs text-foreground">{name}</code></span>
              ))}
              {`: ${field.does}`}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function AddressRow({ address, readOnly }: { readonly address: string; readonly readOnly: boolean }) {
  if (readOnly) {
    return <SettingRow label={ADDRESS_LABEL} help={ADDRESS_HELP} readOnly value={address} testId="webhook-address" />;
  }
  return (
    <SettingRow label={ADDRESS_LABEL} help={ADDRESS_HELP} testId="webhook-address">
      <div className="flex items-center gap-2">
        <Input readOnly value={address} aria-label={ADDRESS_LABEL} className="font-mono text-xs" />
        <CopyButton text={address} />
      </div>
    </SettingRow>
  );
}

export interface AddressCardProps {
  /** The address as the server sent it; undefined when it was left out for this person's role. */
  readonly address: string | undefined;
  readonly readOnly: boolean;
}

export function AddressCard({ address, readOnly }: AddressCardProps) {
  return (
    <SettingsCard alwaysOpen title={ADDRESS_TITLE} description={ADDRESS_LINE} testId="webhook-address-card">
      {address ? (
        <>
          <AddressRow address={address} readOnly={readOnly} />
          <div className="py-4"><ExampleRequest address={address} /></div>
        </>
      ) : (
        <p className="m-0 py-4 text-sm text-muted-foreground" data-testid="webhook-address-hidden">{WEBHOOK_ADDRESS_HIDDEN_TEXT}</p>
      )}
    </SettingsCard>
  );
}
