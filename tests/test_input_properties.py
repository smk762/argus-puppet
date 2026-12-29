"""Property tests for code that reads input it does not control (#39): the raw-body counters behind the request
caps, curator's age answer, a set path under the data root and a model archive.

Each property is what must hold for any input: a count is never under what the parser will find, an age is never
above an estimate the answer holds, a fenced path never leaves its root, an archive member is never read past its
pinned size. Where a second reading is cheap (the server's own JSON parser, a model of the age rule written the
other way round), the property is agreement with it.
"""

from __future__ import annotations

import io
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi import HTTPException
from hypothesis import assume, example, given
from hypothesis import strategies as st
from pydantic_core import from_json

from argus_puppet import weights
from argus_puppet.age import ADULT_AGE, AgeUnavailable, min_age_from_payload, parse_age_years
from argus_puppet.config import Settings
from argus_puppet.server.app import (
    PERSON_JSON_FLOOR,
    _key_counter,
    fence_set_path,
    max_people_in,
    max_results_in,
    set_precheck,
)

# ── request bounds ───────────────────────────────────────────────────────────────────────────────────────────────

COUNTED = ("image_sha256", "keypoints")
NAMES = st.sampled_from([*COUNTED, "keypoint", "keypoints_", "Keypoints", "people", "x", ""])
WS = st.sampled_from(["", "", " ", "\n", "\t", "\r\n  "])


@st.composite
def encoded_strings(draw, text=NAMES) -> str:
    """A JSON string token for *text* with any of its characters written as a ``\\u`` escape, in either hex case."""
    out = []
    for ch in draw(text):
        how = draw(st.sampled_from(["plain", "plain", "plain", "lower", "upper", "mixed"]))
        code = f"{ord(ch):04x}"
        if how == "plain" and ch not in '"\\':
            out.append(ch)
        elif how == "upper":
            out.append("\\u" + code.upper())
        elif how == "mixed":
            out.append("\\u" + "".join(c.upper() if draw(st.booleans()) else c for c in code))
        else:
            out.append("\\u" + code)
    return '"' + "".join(out) + '"'


# String values that look like a counted key without being one, and keys hidden one level of quoting down.
DECOYS = st.sampled_from(
    [
        json.dumps('"keypoints"'),
        json.dumps('{"keypoints": [], "image_sha256": "x"}'),
        json.dumps("\\u006beypoints"),
        '"\\\\u006beypoints"',
        '"\\\\"',
    ]
)
LEAVES = st.one_of(
    st.sampled_from(["null", "true", "0", "-1.5e3", "[]", "{}"]),
    encoded_strings(),
    DECOYS,
)


def _array(items: list[tuple[str, str, str]]) -> str:
    return "[" + ",".join(before + value + after for before, value, after in items) + "]"


def _object(items: list[tuple[str, str, str, str]]) -> str:
    return "{" + ",".join(before + key + mid + ":" + value for before, key, mid, value in items) + "}"


def _nest(children: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    return st.one_of(
        st.lists(st.tuples(WS, children, WS), max_size=4).map(_array),
        st.lists(st.tuples(WS, st.one_of(encoded_strings(), DECOYS), WS, children), max_size=4).map(_object),
    )


raw_json = st.tuples(WS, st.recursive(LEAVES, _nest, max_leaves=25), WS).map("".join)


def occurrences(value: object, key: str) -> int:
    """How many times *key* names a member anywhere in a parsed JSON value."""
    if isinstance(value, dict):
        return sum((k == key) + occurrences(v, key) for k, v in value.items())
    if isinstance(value, list):
        return sum(occurrences(v, key) for v in value)
    return 0


def _parsed(body: bytes) -> object:
    """The body as the server's validator reads it (``model_validate_json`` parses with the same reader)."""
    try:
        return from_json(body)
    except ValueError:
        assume(False)


@given(raw_json)
@example('{"\\u006beypoints":1,"keypoint\\u0073":[{"\\u004Beypoints":0}]}')
@example('{"\\u0069\\u006d\\u0061\\u0067\\u0065\\u005f\\u0073\\u0068\\u0061\\u0032\\u0035\\u0036":0}')
@example('{"k":"\\"keypoints\\"","keypoints":{"keypoints":[]}}')
# A counted key whose only escape is written with upper-case hex digits (the generated bodies rarely hold one).
@example('{"\\u006Beypoints":[]}')
@example('{"results":[{"image\\u005Fsha256":"0","people":[{"keyp\\u006Fi\\u006Ets":[]}]}]}')
def test_the_raw_count_is_never_under_what_the_parser_finds(text: str) -> None:
    body = text.encode()
    value = _parsed(body)
    assert value == json.loads(text)  # the two readers agree on what the body says
    for key, count in (("image_sha256", max_results_in), ("keypoints", max_people_in)):
        assert count(body) >= occurrences(value, key)


@given(key=st.text("abk_25", min_size=1, max_size=6), data=st.data())
def test_a_key_counter_bounds_its_own_key_however_it_is_written(key: str, data) -> None:
    names = st.one_of(st.just(key), st.sampled_from([key[:-1], key + key[-1], key.upper(), "x"]))
    text = data.draw(
        st.recursive(
            st.one_of(st.just("0"), encoded_strings(names)),
            lambda kids: st.one_of(
                st.lists(st.tuples(WS, kids, WS), max_size=3).map(_array),
                st.lists(st.tuples(WS, encoded_strings(names), WS, kids), max_size=3).map(_object),
            ),
            max_leaves=12,
        )
    )
    assert _key_counter(key)(text.encode()) >= occurrences(_parsed(text.encode()), key)


# Bodies at, one under and one over a cap, as an encoder writes them (an escaped key counts once per escape, which
# would hide a cap that is off by one): a list of results, each with some people.
def _crowded(results: int, found: int) -> str:
    first = '{"image_sha256":"0","people":[' + ",".join(['{"keypoints":[]}'] * found) + "]}"
    return '{"results":[' + ",".join([first, *['{"image_sha256":"0","people":[]}'] * (results - 1)]) + "]}"


crowded_json = st.builds(_crowded, st.integers(1, 8), st.integers(0, 4))


@given(text=st.one_of(raw_json, crowded_json), sets=st.sampled_from([1, 2]), max_results=st.integers(1, 3))
def test_the_precheck_refuses_every_body_over_a_cap(text: str, sets: int, max_results: int) -> None:
    settings = Settings(model_dir=Path("models"), device="cpu", max_set_results=max_results, max_json_bytes=4096)
    body = text.encode()
    value = _parsed(body)
    results, people = occurrences(value, "image_sha256"), occurrences(value, "keypoints")
    over = results > max_results * sets or people > 4096 // PERSON_JSON_FLOOR
    try:
        set_precheck(settings, sets)(body)
    except HTTPException as exc:
        assert exc.status_code == 413
        # A refusal is for a count over a cap; the raw count may be above the parsed one, never below it.
        assert max_results_in(body) > max_results * sets or max_people_in(body) > 4096 // PERSON_JSON_FLOOR
    else:
        assert not over


# ── age check ────────────────────────────────────────────────────────────────────────────────────────────────────

BAD_ESTIMATES = st.sampled_from(
    [None, True, False, float("nan"), float("inf"), float("-inf"), -1, -0.5, -1e-300, "30", [30], {}, 10**400]
)
GOOD_ESTIMATES = st.one_of(
    st.sampled_from([0, 0.0, 17, 17.999, 18, 18.0, 30.5, 10**30]), st.floats(0, 120), st.integers(0, 120)
)
ESTIMATES = st.one_of(GOOD_ESTIMATES, GOOD_ESTIMATES, BAD_ESTIMATES)
FACE_INDEXES = st.one_of(st.integers(-2, 4), st.sampled_from([None, None, True, False, 0.0, 1.0, "0", [0], 10**30]))
JUNK = st.sampled_from([None, 0, "junk", [], True, float("nan")])


def _with_estimate(estimate: object, **extra: object) -> dict:
    return {"age_estimate_years": estimate, "bbox": [0, 0, 10, 10], **extra}


faces = st.one_of(
    ESTIMATES.map(_with_estimate),
    ESTIMATES.map(_with_estimate),
    st.just({"bbox": [0, 0, 1, 1]}),
    JUNK,
)
people = st.one_of(
    st.builds(lambda e, i: _with_estimate(e, face_index=i), ESTIMATES, FACE_INDEXES),
    st.builds(lambda e, i: _with_estimate(e, face_index=i), ESTIMATES, FACE_INDEXES),
    ESTIMATES.map(_with_estimate),
    st.just({"face_index": 0}),
    JUNK,
)


@st.composite
def answers(draw) -> object:
    """Curator's answer, well formed or wrong in any one or several places."""
    payload: dict = {
        "source": "mivolo",
        "faces": draw(st.lists(faces, max_size=4)),
        "people_check": "ok",
        "people": draw(st.lists(people, max_size=4)),
    }
    for _ in range(draw(st.sampled_from([0, 0, 0, 1, 2]))):
        key = draw(st.sampled_from(["source", "faces", "people_check", "people"]))
        how = draw(st.sampled_from(["drop", "junk", "value"]))
        if how == "drop":
            payload.pop(key, None)
        elif how == "junk":
            payload[key] = draw(JUNK)
        else:
            payload[key] = draw(
                st.sampled_from(["mivolo", "fairface", "ok", "OK", "detection_failed", "body_ages_failed", "skipped"])
            )
    return payload


any_json = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=8)),
    lambda kids: st.one_of(
        st.lists(kids, max_size=4),
        st.dictionaries(
            st.sampled_from(["faces", "people", "people_check", "source", "age_estimate_years", "face_index"]),
            kids,
            max_size=5,
        ),
    ),
    max_leaves=20,
)


def is_estimate(value: object) -> bool:
    """A real number of years: an int or float that is not a bool, is finite and is not negative."""
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max  # NaN fails both comparisons


def expected_min_age(payload: object) -> float | None | type[AgeUnavailable]:
    """The age rule written as "what would have to be true to vouch", not as the code's sequence of refusals."""
    if type(payload) is not dict:
        return AgeUnavailable
    found_faces, bodies = payload.get("faces"), payload.get("people")
    vouches = (
        type(found_faces) is list
        and type(bodies) is list
        and payload.get("source") == "mivolo"
        and payload.get("people_check") == "ok"
        and all(type(f) is dict and is_estimate(f.get("age_estimate_years")) for f in found_faces)
        and all(type(p) is dict for p in bodies)
    )
    if not vouches:
        return AgeUnavailable
    ages = [f["age_estimate_years"] for f in found_faces]
    for person in bodies:
        index = person.get("face_index")
        if index is not None and (type(index) is not int or index not in range(len(found_faces))):
            return AgeUnavailable  # matched to a face that was not returned
        if is_estimate(person.get("age_estimate_years")):
            ages.append(person["age_estimate_years"])
        elif index is None:
            return AgeUnavailable  # nothing vouches for this body: not its own estimate, not a face that was returned
    return float(min(ages)) if ages else None


def estimates_in(payload: dict) -> list[float]:
    """Every real estimate the answer holds, on a face or a body."""
    out = []
    for key in ("faces", "people"):
        items = payload.get(key)
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and is_estimate(item.get("age_estimate_years")):
                out.append(float(item["age_estimate_years"]))
    return out


@given(st.one_of(answers(), answers(), any_json))
# Found by this test: a body check reported as something other than text was an error of another kind, not a refusal.
@example({"faces": [], "people_check": []})
@example({"source": "mivolo", "faces": [], "people_check": {"ok": True}, "people": []})
def test_the_age_is_unavailable_or_no_greater_than_any_estimate(payload: object) -> None:
    want = expected_min_age(payload)
    try:
        got = min_age_from_payload(payload)
    except AgeUnavailable:
        assert want is AgeUnavailable
        return
    assert want is not AgeUnavailable
    assert isinstance(payload, dict)
    if got is None:
        # Nobody found: only when the body pass ran and neither list holds anyone.
        assert want is None
        assert payload["people_check"] == "ok" and payload["faces"] == [] and payload["people"] == []
        return
    assert type(got) is float and math.isfinite(got) and got >= 0
    assert got == want
    held = estimates_in(payload)
    assert got in held and got == min(held)  # an estimate the answer holds, and the lowest of them
    # The rule a caller applies can never pass a frame holding an estimate under 18.
    assert (got < ADULT_AGE) == any(e < ADULT_AGE for e in held)


@given(st.one_of(BAD_ESTIMATES, GOOD_ESTIMATES, st.floats(), st.integers(), st.text(max_size=4), st.booleans()))
def test_years_is_a_real_number_of_years_or_nothing(value: object) -> None:
    got = parse_age_years(value)
    if is_estimate(value):
        assert type(got) is float and got == float(value) and got >= 0
    else:
        assert got is None


@given(payload=answers(), bad=BAD_ESTIMATES, index=FACE_INDEXES, data=st.data())
def test_a_bad_estimate_or_face_index_never_counts(payload, bad: object, index: object, data) -> None:
    assume(expected_min_age(payload) is not AgeUnavailable)
    found_faces, bodies = payload["faces"], payload["people"]
    # A face with a bad estimate: the answer cannot vouch, whatever else it holds.
    at = data.draw(st.integers(0, len(found_faces)))
    spoiled = {**payload, "faces": [*found_faces[:at], _with_estimate(bad), *found_faces[at:]]}
    with pytest.raises(AgeUnavailable):
        min_age_from_payload(spoiled)
    # A body with a bad estimate counts only through a face that was returned, named by a real int index.
    body = _with_estimate(bad, face_index=index)
    with_body = {**payload, "people": [*bodies, body]}
    if type(index) is int and 0 <= index < len(found_faces):
        assert min_age_from_payload(with_body) == min_age_from_payload(payload)
    else:
        with pytest.raises(AgeUnavailable):
            min_age_from_payload(with_body)


# ── a set path under the data root ───────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def fenced(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, Path]:
    """A data root holding a folder, a link to itself, a link out of the root and a link to a folder inside it."""
    base = tmp_path_factory.mktemp("fence")
    root = base / "root"
    (root / "a" / "b").mkdir(parents=True)
    (base / "outside" / "secret").mkdir(parents=True)
    (root / "loop").symlink_to("loop")
    (root / "out").symlink_to(base / "outside")
    (root / "a" / "up").symlink_to("../out")
    (root / "in").symlink_to("a")
    return Settings(model_dir=base / "models", device="cpu", data_root=root.resolve()), root.resolve()


SEGMENTS = st.sampled_from(["a", "b", "loop", "out", "in", "up", "secret", "..", ".", "x", ""])


@given(path=st.one_of(st.lists(SEGMENTS, max_size=6).map("/".join), st.text(max_size=12)))
@example(path="loop/../out")
@example(path="loop/../out/secret")
@example(path="a/up/secret")
@example(path="in/../out")
def test_a_set_path_never_leaves_the_data_root(fenced: tuple[Settings, Path], path: str) -> None:
    settings, root = fenced
    try:
        target = fence_set_path(settings, path)
    except HTTPException as exc:
        assert exc.status_code in (400, 404)
        return
    assert target == root or target.is_relative_to(root)
    assert target.is_dir()
    resolved = target.resolve(strict=True)
    assert resolved == target  # resolved until it stops changing: no link is left to follow
    assert not any(p.is_symlink() for p in (target, *target.parents))


# ── a model archive ──────────────────────────────────────────────────────────────────────────────────────────────

MEMBER = "end2end.onnx"
MEMBER_NAMES = st.sampled_from([MEMBER, f"model/{MEMBER}", f"../{MEMBER}", f"/abs/{MEMBER}", f"a\\{MEMBER}", "other"])
PAYLOADS = st.one_of(st.binary(max_size=64), st.integers(0, 70_000).map(lambda n: b"\0" * n))


def _declare(archive: bytes, name: str, size: int) -> bytes:
    """The archive with every header of member *name* declaring an uncompressed size of *size* bytes."""
    raw = bytearray(archive)
    encoded = name.encode()
    for signature, size_at, name_at in ((b"PK\x03\x04", 22, 30), (b"PK\x01\x02", 24, 46)):
        at = raw.find(signature)
        while at != -1:
            if raw[at + name_at : at + name_at + len(encoded)] == encoded:
                struct.pack_into("<I", raw, at + size_at, size)
            at = raw.find(signature, at + 4)
    return bytes(raw)


def _zip(members: dict[str, bytes], compression: int = zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return buf.getvalue()


@st.composite
def archives(draw) -> tuple[bytes, int, dict[str, bytes]]:
    """A zip, the pinned size to ask for, and what its members really hold. A member's declared size may lie."""
    members = draw(st.dictionaries(MEMBER_NAMES, PAYLOADS, max_size=3))
    archive = _zip(members, draw(st.sampled_from([zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])))
    sizes = [len(p) for p in members.values()] or [0]
    expected = draw(st.one_of(st.sampled_from(sizes), st.integers(0, 80)))
    for name in members:
        if draw(st.booleans()):
            archive = _declare(archive, name, draw(st.one_of(st.just(expected), st.integers(0, 80))))
    if draw(st.sampled_from([False, False, False, True])):  # damaged in transit
        cut = draw(st.integers(0, len(archive)))
        archive = archive[:cut] + draw(st.binary(max_size=4)) + archive[cut + draw(st.integers(0, 4)) :]
    return archive, expected, members


@given(archives())
# Found by this test: a member holding more than it declares, and a damaged archive (a member that starts nowhere, a
# directory naming a format version that does not exist) came back as zipfile's own errors, not as a refusal.
@example((_declare(_zip({MEMBER: b"x" * 100}), MEMBER, 10), 10, {MEMBER: b"x" * 100}))
@example((_zip({MEMBER: b""})[1:], 0, {MEMBER: b""}))
@example(
    (_zip({MEMBER: b"abc"}).replace(b"PK\x01\x02\x14\x03\x14\x00", b"PK\x01\x02\x14\x03\xff\x00"), 3, {MEMBER: b"abc"})
)
def test_an_archive_member_is_never_read_past_its_pinned_size(case) -> None:
    archive, expected, members = case
    asked: list[int | None] = []
    real_read = zipfile.ZipExtFile.read

    def read(self, n=-1):
        asked.append(n)
        return real_read(self, n)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(zipfile.ZipExtFile, "read", read)
        try:
            got = weights.extract_member(archive, MEMBER, expected)
        except weights.WeightsError:
            got = None  # a refusal is fine, and it is the only error there is
    # Every read named its limit, and none was past the pinned size (one byte over is how "more" is seen).
    assert all(n is not None and 0 <= n <= expected + 1 for n in asked)
    if got is None:
        return
    assert len(got) == expected
    # What comes back is the one member of that name, whole.
    matching = [p for name, p in members.items() if name.replace("\\", "/").rsplit("/", 1)[-1] == MEMBER]
    assert got in matching
