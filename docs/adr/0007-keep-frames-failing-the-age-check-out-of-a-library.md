---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [safety, privacy, age]
---

# 0007. Keep a frame that fails the age check out of a pose library, and fail closed

## Context and problem

A pose library is built from a folder of photos and then drives generation (#1, phase 4). The suite keeps a frame
where any face or body reads under 18 out of such material, background people included (`docs/index.md` "Privacy and
the age fail-safe"). Puppet can't estimate age itself. argus-curator can (`POST /faces?body=true`).

## Decision drivers

- The epic requires "the suite's existing age fail-safe for any real-person input" (#1, "Shape").
- Images should leave the host only when an operator asks for it and points them somewhere (`docs/index.md`).
- Talking to a sibling goes over HTTP, never through an import (cortex ADR-0002).

## Considered options

1. **An opt-in check (`--age-check` / `AgeGate`) that calls curator at a URL taken only from settings, and excludes
   anything that can't be vouched for.** Chosen (#3, "Conditioning"; #9, "Peer URL").
2. Other options are not recorded.

## Decision

`src/argus_puppet/age.py`'s `HttpAgeEstimator` calls curator at `Settings.age_url`: `ARGUS_PUPPET_AGE_URL`, else the
suite-wide `ARGUS_CURATOR_URL`. It allows exactly one host, with a timeout and a deadline and no redirects. An image
is kept only when every face and body reads 18 or over. An unreachable curator, an error, a face without an estimate,
nobody estimated, or an image that no longer matches its hash all exclude it (`min_age_from_payload` fails closed).
Without the flag nothing is sent, and the HTTP service has no route that runs the check (`docs/index.md`). A
malformed URL is a startup `ConfigError`, never "unset" (#9). Tests are listed in INVARIANTS.md.

## Consequences

- Good: no library entry from a frame that failed or couldn't take the check, and no image sent unasked.
- Bad: the check is opt-in. A library built without it records `age_checked: false`, and its sources should be
  treated as unchecked (`docs/index.md`).
- Bad: building a checked library needs a reachable curator. If not a single image could be checked, the CLI writes
  no library (`docs/index.md`).

## When to revisit

Not recorded.

## Sources

- smk762/argus-puppet#1 ("Shape"); smk762/argus-puppet#3; smk762/argus-puppet#9.
- `docs/index.md` "Privacy and the age fail-safe"; INVARIANTS.md.
- cortex ADR-0002.
