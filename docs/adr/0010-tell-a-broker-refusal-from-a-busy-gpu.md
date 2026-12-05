---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, errors]
---

# 0010. Tell a broker refusal apart from a busy GPU

## Context and problem

Puppet leases the GPU through argus-iris (cortex ADR-0004). When a lease fails, the caller needs to know whether to
retry. A busy GPU clears up on its own. A bad token or an unreadable broker reply doesn't. Before #8, puppet put
cortex's `BrokerError` with the busy errors, so a misconfigured token came back as "busy, retry later" (#8, "Broker
refusals").

## Decision drivers

- In cortex 0.13, `BrokerError` covers exactly two cases: a 4xx other than 404, or a reply the client can't read.
  Busy is `GpuLeaseRefused`/`GpuLeaseTimeout` (#8).
- The broker token must never appear in an error (#8; #9, "Token scrub").

## Considered options

1. **Two groups: `LEASE_ERRORS` (busy: 503 with `Retry-After`) and `OPERATOR_ERRORS` (`CoordinatorInvalid`,
   `BrokerError`: 503 without it, with an operator-facing message and the token scrubbed).** Chosen (#8).
2. **Telling them apart by parsing status strings.** Not done: "Status strings are not parsed" (#8).

## Decision

`src/argus_puppet/gpu.py` sorts errors into `LEASE_ERRORS` and `OPERATOR_ERRORS` by exception type.
`operator_message` scrubs the token, which it reads through `argus_cortex.settings.get`, so a token in the suite file
is scrubbed too (#9). The CLI prints the same text. Tests drive a real `BrokerCoordinator` over `httpx.MockTransport`
(#8; INVARIANTS.md).

## Consequences

- Good: callers retry only what retrying can fix, and operators see what to fix.
- Bad: the grouping depends on cortex's error taxonomy, so a cortex minor that changes it needs this checked again.

## When to revisit

When cortex changes what `BrokerError` covers.

## Sources

- smk762/argus-puppet#8 ("Broker refusals"); smk762/argus-puppet#9 ("Token scrub").
- cortex ADR-0004; INVARIANTS.md.
