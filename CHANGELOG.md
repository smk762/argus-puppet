# Changelog

Notable changes to `argus-puppet`. The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions
come from git tags via `hatch-vcs`. `puppet_version` is the version of the wire contract, not of the package.

## [Unreleased]

### Security

- `ARGUS_PUPPET_READ_ONLY` in the suite settings file now works under compose. `compose.yaml` passed `0` when it was
  unset, and that won over the file. **A host whose `/etc/argus/suite.env` already sets it to `1` becomes read-only when
  it takes this `compose.yaml`**, and a mistyped value there stops the start. To keep such a host writable, set
  `ARGUS_PUPPET_READ_ONLY=0` in `.env`.

### Fixed

- A curator token that is not printable ASCII leaves the image unchecked, instead of ending
  `library build --age-check` with a traceback. A line break inside it no longer puts the token in the traceback a
  Python caller logs (argus-cortex 0.29).
- The age check sends curator's token (`ARGUS_CURATOR_API_TOKEN`). Without it, a curator that requires the token
  refused every check.
- A sidecar that names its image in another letter case is checked for staleness again on a case-insensitive
  filesystem.
- A file over `ARGUS_PUPPET_MAX_UPLOAD_BYTES` is refused without first being read whole into memory.
- A capped folder scan no longer counts images that fail before they are posed, so a run of broken files cannot stop
  every call short of the rest of the folder.
- `render`, the `--out` JSON documents and `schema` replace their output file in one step, so a failed or interrupted
  write leaves the earlier file whole. Control images and JSON documents are now mode 640, as sidecars are.
- A scan reports an already posed image that is now over the byte cap as `too_large`, not `exists`. Its sidecar is left
  as it is.

### Changed

- **Breaking:** every request, reads included, is refused with 403 `untrusted Host` unless its `Host` is an IP
  address, `localhost`, `puppet`, `argus-puppet` or listed in `ARGUS_PUPPET_TRUSTED_HOSTS`. If callers or a reverse
  proxy reach puppet by any other name, list it there.

### Removed

- `argus_puppet.skeleton.FACE_SIZE`, which nothing read.

### Added

- `ARGUS_PUPPET_AGE_SOURCES` lists the age estimators whose answer the age check accepts. The default is `mivolo`, as
  before.

## [0.6.0] - 2026-12-27

### Added

- A release tag now creates its GitHub Release, with the version's section of this file as notes and the wheel and
  sdist attached, once the version is on PyPI.
- `.env.example`, generated from the settings puppet declares (`argus_puppet.declared`). CI fails when it is stale.

### Changed

- **Breaking:** Python 3.12 is the minimum (argus-cortex 0.23 needs it). The images run on Python 3.13.
- **Breaking:** a request path with a leading `/`, a `..` segment or a drive letter is refused with 422 by the request
  model, where it used to be 400. Other paths that leave the data root, such as a symlink, still get 400.
- The wire models come from `argus_cortex.pose_wire`; `argus_puppet.models` re-exports them under the same names. The
  shared models check more: for example, an unusable item needs its `unusable_reason` from `puppet_version` 1.2 on.
- argus-cortex 0.23.
- Every `ARGUS_PUPPET_*` setting is also read from the suite file, behind the environment. Only
  `ARGUS_PUPPET_READ_ONLY` and `ARGUS_PUPPET_AGE_URL` were before. No variable is renamed.
- The age check refuses an answer that does not name `mivolo` as its source. A missing source used to be accepted.
- `render` refuses a folder where two sources would write the same control image, before it draws anything.
- Sidecar search skips hidden files and folders.
- Sidecars and pose libraries are written with mode 640 (0.5.0 wrote 600): their group can read them, other users
  cannot.
- A scan re-poses an image whose bytes no longer match its sidecar's `image_sha256`. It used to keep the old pose.

### Fixed

- `render` no longer writes over the photo's own sidecar when the output path names it.
- A folder run with `max_images` 0 takes no GPU lease, and progress reports the number of images that will run.
- Drawing a pose with points far outside the canvas no longer uses memory in proportion to their distance.
- `js_divergence` refuses counts that are not finite, and `--threshold` a value that is not.
- `ARGUS_PUPPET_AGE_URL` without a host stops the start; it was accepted, and every age check then failed.

## [0.5.0] - 2026-12-18

Wire 1.4 (additive): pose adherence, and control images in one call.

### Added

- Pose adherence: whether a generated image holds the pose it was asked for. `POST /adherence` and
  `argus-puppet adherence`, which exits 1 when the pose is not held. A mirrored figure does not adhere, and is reported
  as mirrored. The default threshold (0.25) is not calibrated on real ControlNet output.
- `POST /control`: an image in, its control PNG out. An image with nobody in it is a 422, not a black picture.
- The age check finds curator through the suite-wide `ARGUS_CURATOR_URL` when `ARGUS_PUPPET_AGE_URL` is not set.
- `GET /health` carries the suite's shared health fields beside puppet's own.
- Compose services carry the suite's discovery labels.

### Changed

- **Breaking:** the broker token is not sent over plain `http://` unless the broker is on loopback or named in
  `ARGUS_PLAIN_HTTP_KEY_HOSTS`. Without one of those, or https, leases use the fallback coordinator.
- Compose mounts the suite directory (`/etc/argus`, read-only) and joins group 8120 to read it.
- A malformed curator URL is a configuration error that names the variable, not "no URL".
- argus-cortex 0.22.
- Only a final `vX.Y.Z` tag moves `latest` and `latest-gpu`; a tag such as `v0.2.0rc1` used to.

### Fixed

- Library sampling treats a pose that shares no joint with the mean as infinitely far, not as a perfect match.
- A pose and its mirror image always canonicalise to the same pose, ties included.
- A model file rewritten within one clock tick is hashed again rather than trusted.
- A failed CUDA driver probe can no longer be read by another thread as "no problem".
- One control image that cannot be written no longer stops the rest of a `render` folder.
- `render` refuses to write over the photo or sidecar it is rendering.
- An image skipped for leaving the data root no longer blocks a sibling with the same stem.
- `js_divergence` refuses a mapping compared with a sequence.
- An invalid combination of `/control` options is a 400, not a 500.
- An unreadable model archive or a malformed age answer is refused with its own error rather than a crash.

## [0.4.0] - 2026-11-21

Wire 1.3 (additive): puppet reports the GPU it really has.

### Added

- `/health`: `cuda_unavailable` (why CUDA cannot be used) and `last_lease_via` (`local`, `broker` or `fallback`).

### Changed

- **Breaking:** `ARGUS_PUPPET_DEVICE=cuda` with no usable GPU answers 503 and says how to fix it. It used to fall back
  to the CPU with a warning; `auto` (the default) keeps the fallback.
- **Breaking:** the compose GPU service is `argus-puppet` (was `puppet-gpu`), so argus-iris attributes the container's
  VRAM to puppet's tenant.

### Fixed

- `ARGUS_PUPPET_DEVICE=auto` on a `-gpu` image without a GPU runs on the CPU, reports `device: cpu`, logs the reason
  once and takes no GPU lease.
- A token or request that argus-iris refuses is a 503 without `Retry-After`, not "GPU busy". The token is never echoed.

## [0.3.1] - 2026-11-21

No wire or metric changes (`puppet_version` stays 1.2).

### Changed

- argus-cortex 0.13: the GPU broker client registers its tenant manifest again after the broker restarts.
- The `server` extra includes the CLI.
- An image is checked to report the tagged version before it is pushed.

## [0.3.0] - 2026-11-21

Wire 1.2 (additive): puppet says why a pose cannot be used by the set metrics. No metric value changed.

### Added

- `unusable_reason` on each item in `/stats`, each match in `/compare` and each library build, with counts by reason.
  The CLI prints the breakdown.

## [0.2.0] - 2026-11-21

Wire 1.1 (additive): labels come with the pose.

### Added

- Each person in a `POST /pose` response and in new sidecars carries `labels` (stance, arms, facing). Existing
  sidecars stay as they are unless a scan runs with overwrite.

### Changed

- `/stats`, `/compare` and library builds always work labels out from the keypoints and ignore stored ones.

### Fixed

- `argus-puppet library build --dedupe-threshold` defaults to the library's 0.04. The CLI used 0.08, which dropped more
  poses than intended.
- The help for `compare --threshold` and the `CompareRequest.threshold` description said 0.08; the value was always
  0.04.

## [0.1.0] - 2026-11-21

First release: body pose for the Argus suite, as a library, a CLI and an HTTP service on port 8220.

### Added

- Extraction: whole-body keypoints (COCO-WholeBody 133) for every person, with the primary subject marked, written as
  `<stem>.pose.json` sidecars. The models are pinned by SHA-256 and fetched with `argus-puppet models fetch`.
- Set metrics: pose diversity, clusters and coverage by stance, arms and facing (`/stats`), and a comparison of outputs
  against a training set (`/compare`). The thresholds are calibrated on synthetic poses only.
- Conditioning: OpenPose-convention ControlNet images (`/render`) and a deduplicated pose library with an optional age
  check that fails closed.
- Images: `ghcr.io/smk762/argus-puppet` (CPU) and the `-gpu` variant.
