#!/usr/bin/env python3
"""Writes the licence notices of the crates TabX is built from, which go with
every release as THIRD-PARTY-LICENSES.txt:

    python3 scripts/third_party_licenses.py > THIRD-PARTY-LICENSES.txt

Run it again after a change of the dependencies (the build workflow checks
that the file is up to date). It reads the crates' licence files from Cargo's
download folder, so build the engine first. Every crate offered under the MIT
licence is used under it, the others are under TabX's own licence.
"""

import json
import os
import subprocess
import sys

MIT_TEXT = "Permission is hereby granted, free of charge"


def main():
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"],
            capture_output=True, check=True, text=True,
        ).stdout
    )
    # Every crate the engine is built from (not those only for tests), on any
    # platform. `cargo tree` knows which optional ones are used; the graph of
    # `cargo metadata` has some that are not.
    tree = subprocess.run(
        ["cargo", "tree", "--locked", "--target", "all", "--edges", "normal", "--prefix", "none",
         "--format", "{p}"],
        capture_output=True, check=True, text=True,
    ).stdout
    used = {(line.split()[0], line.split()[1].lstrip("v")) for line in tree.splitlines() if line.strip()}
    root = metadata["resolve"]["root"]
    crates = sorted(
        (p for p in metadata["packages"] if (p["name"], p["version"]) in used and p["id"] != root),
        key=lambda p: (p["name"], p["version"]),
    )

    out = [
        "Third-party software in TabX",
        "",
        "TabX is free software under the GNU General Public License, version 3 or",
        "(at your option) any later version; the full text is in LICENSE. It is",
        "built from the following crates (Rust libraries), whose licence notices",
        "are below. Where a crate offers a choice of licences, TabX uses it under",
        "the MIT licence.",
        "",
    ]
    for p in crates:
        out.append(f"  {p['name']} {p['version']} ({p['license']})")
    for p in crates:
        directory = os.path.dirname(p["manifest_path"])
        files = sorted(os.listdir(directory))
        out += ["", "-" * 78, f"{p['name']} {p['version']}: {p['license']}"]
        if p.get("repository"):
            out.append(p["repository"])
        out.append("")
        if "GPL-3.0" in p["license"]:
            out.append("Licensed under the GPL-3.0 or any later version, as TabX is: the text is in LICENSE.")
            continue
        if "MIT" not in p["license"]:
            sys.exit(f"{p['name']}: no licence text for {p['license']}")
        mit = [f for f in files if f.upper().startswith(("LICENSE", "LICENCE", "COPYING"))
               and MIT_TEXT in read(directory, f)]
        if not mit:
            sys.exit(f"{p['name']}: no MIT licence file in {directory}")
        text = read(directory, mit[0]).strip()
        if "Copyright" not in text and p.get("authors"):
            out.append("Copyright (c) " + ", ".join(p["authors"]))
            out.append("")
        out.append(text)
        # Another licence that applies as well as the MIT one.
        if "Unicode" in p["license"]:
            unicode = [f for f in files if "UNICODE" in f.upper()]
            if not unicode:
                sys.exit(f"{p['name']}: no Unicode licence file in {directory}")
            out += ["", read(directory, unicode[0]).strip()]
    print("\n".join(out))


def read(directory, name):
    with open(os.path.join(directory, name), encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    main()
