# How to write a workflow file

A workflow takes one piece of work through its steps. The file is YAML. People do not read it: they read a picture that code draws from it.

```yaml
name: change-to-live          # small letters, numbers and dashes. It never changes
title: Take a change live     # what people call it
about: ${repo}#${pull}        # what one run is about, made of facts
facts: {repo: text, pull: number, urgent: yes/no}   # what a run asks for when it starts
starts: {by: hand}
steps:
  - id: tests                 # its name for other steps
    title: Wait for its tests # what people see
    check: github.pull-request
    with: {repo: "${repo}", number: "${pull}"}
    until: {fact: tests, not_in: [running]}    # ask again until this holds
    expect: {fact: tests, in: [passed]}        # and fail the run unless this does
  - id: review
    title: Review it
    after: [tests]            # the steps that come before it. With no `after` it starts at once
    agent: Reviewer
    does: Review pull request ${pull}.
    gives: {risk: {one_of: [low, high]}, notes: text}
  - id: approve
    title: Approve it
    after: [review]
    approval: [{from: [role:admin], count: 2}]
    valid_for: 1d             # how long a yes counts
  - id: merge
    title: Merge it
    after: [approve]
    check: github.merge
    with: {repo: "${repo}", number: "${pull}", commit: "${tests.commit}", into: "${tests.into}"}
```

**Kinds of value:** text, number, yes/no, time, {one_of: [a, b]}, {list_of: text}. In a rule, yes/no is true or false.

**Each step has exactly one of these**
- `agent` with `does`: an AI agent of this workspace. `gives` names each part of its answer and its kind.
- `people` with `does`: one of these people does it and says so. `gives` is what they enter. `changes: true` if they change something outside.
- `check` with `with`: a fixed call with no AI, from the list below. It may have `until` with `give_up_after: 4h`, `expect`, `may_fail: true` (then later steps can use only `<id>.failed` and `<id>.error`), and `undoes: <id>`.
- `approval`: a list. Every line is needed, each from different people. `from` is who may, `count` how many, `requester_may_approve: true` lets whoever started the run be one (human-in-the-loop confirmation) while `requester_may_approve: false` requires an independent 4-eyes approver. Optional `sensitivity` (`standard`, `sensitive`, `production`, `destructive`) marks risk tier. On Enterprise, `ENTERPRISE_LOCK_INDEPENDENT_APPROVAL` (default `production_and_sensitive`) non-overridably enforces independent approvers on locked steps; when `requester_may_approve` is omitted and a workspace policy is configured, it inherits the workspace policy. In place of `from`, `one_from_each: ["group:Release managers", "group:Security"]` wants one yes from each that it lists.
  A line can be a ticket in another system, in place of people, from a check that says an approval can be read from it: `{ticket: servicenow.change, with: {number: "${ticket}"}, approved_when: {fact: approval, in: [approved]}, refused_when: {fact: approval, in: [rejected]}}`. The two rules are over what that check gives. The ticket has to name everything that will be changed, such as the repository and the pull request, so tell the person that.
  A line can also be `{standing_rule: small-fixes}`: a yes that an admin gave ahead to one kind of change. Only name one that the person names.
  `change.signed` is a change that people sign on its own card, so it needs no approval before it. Its `values` are the values of the template, each as `{name: replicas, value: "6"}`.
- `wait`: `{for: 4h}` or `{until: "${opens}", no_later_than: "${closes}"}`.
- `tell` with `says`: a message to these people. The run does not wait.

**Once for each thing in a list:** give an `agent` or a `check` step `for_each: "${build.files}"`, or a list written in the file, and use `${item}` in it, or `${item.name}` when each thing has parts. `at_once: 5` is how many go at a time. A step that changes something outside cannot have it. Later steps use `<id>.answers` (a list with `item` and what the step gives for it), `<id>.done`, `<id>.not-done`, and with `may_fail: true` also `<id>.failed` and `<id>.error`. Without `may_fail`, one that fails makes the step fail, after the others are done.

**People** are `role:owner`, `role:admin`, `role:editor`, `role:viewer` (each means that role or higher), or `person:` and an email, or `group:` and the name of a group of the organisation's sign-in, such as `"group:Release managers"`. Write a group's name exactly as the person gives it, and ask for it if they have not.

**A branch** is a step with `when`: `{fact: review.risk, in: [high]}`. Compare with in, not_in, over, under, at_least, at_most or empty (true or false), or put rules in `{all: [...]}` or `{any: [...]}`.
- When its rule does not hold, a step is skipped. A step is skipped too when every step in its `after` was skipped.
- So a step after a branch names both ways in `after`: `after: [approve, security]`. It waits for those that run.
- A step cannot use an answer of a step that may have been skipped.

**What starts a run.** `starts: {by: hand}`: a person does. A person can always start it by hand as well. Otherwise `with` gives every fact, because nobody is there to fill it in:
- `{by: schedule, at: "0 9 * * 1", zone: Europe/London, with: {repo: acme/shop}}`: cron's five fields, on the clock of that place, at most once in 5 minutes. `${schedule.time}` is the time it was for. Ask for the zone if you do not know it.
- `{by: ticket, column: review, with: {ticket: "${ticket.id}"}}`: a ticket on this workspace's board comes into that column: inbox, assigned, in_progress, review, blocked, done or failed. It can use `${ticket.id}` and `${ticket.title}`. A ticket that a `ticket.file` step filed starts nothing. One that an agent files does, so no agent step may file a ticket into the column that starts its own workflow.
- `{by: webhook, with: {repo: "${body.repository.name}"}}`: a signed call from another system, with JSON. It can use any `${body.…}`.
  Saving the file starts nothing by itself. A person turns that on, on the workflow's page, and the runs are in that person's name. Say so.

**Filling in:** `${repo}` is a fact, `${tests.commit}` is part of an earlier step's answer, `${about}` is what the run is about.

**A step that changes something outside** needs an approval on every way to it. The approval comes after everything the change uses, because people have to see what they approve.
Only when the person asks, in so many words, that nobody approves it: `without_approval: true` on that step. A step with `undoes` needs no approval and no such flag. The approvals that are left still count on the other ways. The person is warned before they save, and you say it plainly too.

**Never** put a password, a key or a web address in a file.
