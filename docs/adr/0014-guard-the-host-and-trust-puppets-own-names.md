---
status: proposed
date: 2026-12-28
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server]
---

# 0014. Refuse an unlisted Host on every request, and trust puppet's own peer and service names

## Context and problem

The origin guard covers state-changing requests only. A page loaded from a DNS-rebound name could still read a puppet
bound on loopback or a LAN address. SUITE.md names `argus_cortex.server.HostGuard` as the guard for this (#59).
`HostGuard` accepts an IP address, `localhost` and listed names, so on its own it would refuse the suite's callers,
which reach puppet by its peer or service name (`compose.yaml`, the `argus.peer` label).

## Decision drivers

- Reads need the same protection as writes (`argus_cortex.server` module docstring).
- A compose deployment must keep working without a new setting (`compose.yaml`).

## Considered options

1. **`HostGuard`, trusting `ARGUS_PUPPET_TRUSTED_HOSTS` plus `puppet` and `argus-puppet`.** Chosen.
2. **`HostGuard` with the listed names only.** Rejected: every peer call by peer or service name would get 403 until
   each host was configured.

## Decision

`install_guards` in `src/argus_puppet/server/app.py` adds `HostGuard` with the configured trusted hosts and
`OWN_HOSTS`. The two built-in names are trusted for the Host check only, not by the origin guard.

## Consequences

- Good: a rebound public name reads nothing. A single-label name has no public DNS record to rebind.
- Bad: a caller or proxy using another name (including a generated container name such as `<project>-puppet-1`, or a
  renamed compose service) gets 403 until the name is listed. A local resolver can still answer for a single-label
  name, and `puppet` and `argus-puppet` are trusted for the Host check outside a container network too.

## When to revisit

When cortex's `HostGuard` learns a service's own peer name by itself.

## Sources

- smk762/argus-puppet#59; `compose.yaml`; `argus_cortex.server` module docstring.
