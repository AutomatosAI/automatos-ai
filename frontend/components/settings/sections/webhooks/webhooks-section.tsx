"use client";

/**
 * PRD-293 US-409 — Settings → Webhooks (Developer; owners and admins, hosted and enterprise): the address other
 * services send this workspace's messages to, and where a Playbook's own webhook is set. Nothing here is saved:
 * the address comes from the workspace's read (`GET /api/workspaces/current`, through the workspace provider),
 * which sends it to the roles that may see it and leaves it out for the rest. A workspace that did not load shows
 * the failed card with Retry, never an empty page. A person who may manage the workspace, in a section that is not
 * read-only, also has Replace address at the foot of the side column.
 */
import Link from "next/link";
import { ArrowRight } from "lucide-react";

import { SectionFrame, SideCard } from "@/components/settings/parts/section-frame";
import type { LoadingCards } from "@/components/settings/parts/section-frame";
import { sectionReadOf } from "@/components/settings/parts/section-read";
import { SettingsCard } from "@/components/settings/parts/settings-card";
import type { SectionBodyProps } from "@/components/settings/shell/section-bodies";
import { isWorkspaceManager } from "@/components/shared/page/manager-rule";
import { useWorkspace } from "@/components/workspace-provider";
import { settingsSectionHref } from "@/lib/settings/sections";
import { AddressCard } from "./address-card";
import {
  CHANNELS_LINE, CHANNELS_LINK, CHANNELS_TITLE, FAILED_DETAIL, PLAYBOOKS_HREF, PLAYBOOKS_LINE, PLAYBOOKS_LINK,
  PLAYBOOKS_TITLE,
} from "./copy";
import { ReplaceAddress } from "./replace-address";
import type { ReplaceAddressOptions } from "./use-replace-address";
import { useShownAddress } from "./use-shown-address";

const LOADING_CARDS: LoadingCards = { main: 2, side: 1 };
const LINK_CLASS = "inline-flex items-center gap-1.5 text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground";

function PlaybooksCard() {
  return (
    <SettingsCard alwaysOpen title={PLAYBOOKS_TITLE} description={PLAYBOOKS_LINE} testId="webhook-playbooks">
      <div className="py-4">
        <Link href={PLAYBOOKS_HREF} className={LINK_CLASS}>
          {PLAYBOOKS_LINK}
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </Link>
      </div>
    </SettingsCard>
  );
}

function ChannelsFact() {
  return (
    <SideCard title={CHANNELS_TITLE} testId="webhook-channels">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{CHANNELS_LINE}</p>
      <Link href={settingsSectionHref("channels")} className={LINK_CLASS}>{CHANNELS_LINK}</Link>
    </SideCard>
  );
}

interface WebhooksSideProps extends ReplaceAddressOptions {
  /** The person may manage the workspace and the section is not read-only: Replace address is drawn. */
  readonly manages: boolean;
}

function WebhooksSide({ manages, onReplaced, refresh }: WebhooksSideProps) {
  return (
    <>
      <ChannelsFact />
      {manages && <ReplaceAddress onReplaced={onReplaced} refresh={refresh} />}
    </>
  );
}

/** The workspace's read, in the frame's terms: no workspace once the read is over is a failed read. */
function useWorkspaceRead() {
  const { workspace, isLoading, refreshWorkspace } = useWorkspace();
  const read = sectionReadOf(
    [{ data: workspace ?? undefined, isError: !workspace && !isLoading, isFetching: isLoading, refetch: refreshWorkspace }],
    FAILED_DETAIL,
  );
  return { read, workspace, refresh: refreshWorkspace };
}

export function WebhooksSection({ readOnly }: SectionBodyProps) {
  const { read, workspace, refresh } = useWorkspaceRead();
  const address = useShownAddress(workspace?.id, workspace?.webhookUrl || undefined);
  const manages = !readOnly && isWorkspaceManager(workspace?.role);
  return (
    <SectionFrame
      section="webhooks" readOnly={readOnly} read={read} loadingCards={LOADING_CARDS}
      main={workspace ? (
        <>
          <AddressCard address={address.shown} readOnly={readOnly} />
          <PlaybooksCard />
        </>
      ) : null}
      side={workspace ? <WebhooksSide manages={manages} onReplaced={address.keep} refresh={refresh} /> : null}
    />
  );
}
