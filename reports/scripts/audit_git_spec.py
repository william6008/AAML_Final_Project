"""Review every distinct board configuration since the course baseline."""
import collections
import functools
import json
import re
import subprocess

BASE = "5ace82fd26a976fe0d868329087c823f4afa19cc"


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


@functools.lru_cache(None)
def blob(oid):
    return git("cat-file", "blob", oid)


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, obj


def ports(src):
    src = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)
    header = re.search(r"module\s+NPU\s*\((.*?)\)\s*;", src, re.S)[1]
    return sorted(re.sub(r"\s+|\b(?:reg|wire)\b", "", p)
                  for p in header.split(","))


commits = git("rev-list", "--branches", "--remotes", "^" + BASE).splitlines()
seen = set()
configs = collections.defaultdict(set)
review = collections.defaultdict(set)
print("Reachable post-template commits:", len(commits))
for rev in commits:
    changes = git("diff", "--raw", "--no-renames", "--no-abbrev", BASE, rev,
                  "--", "Platform", "tflite-micro", "gemm").splitlines()
    for line in changes:
        info, path = line.split("\t", 1)
        old, new = info.split()[2:4]
        if (path, new) in seen:
            continue
        seen.add((path, new))
        if path.endswith((".xci", ".bd")):
            before, after = [dict(leaves(json.loads(blob(x)))) for x in (old, new)]
            for key in before.keys() | after.keys():
                if before.get(key) != after.get(key):
                    leaf = key[-1]
                    param = key[-3] if key[-2].isdigit() else key[-2]
                    configs[(param, leaf)].add((str(before.get(key)), str(after.get(key))))
        elif path.endswith("/NPU.v"):
            if ports(blob(old)) != ports(blob(new)):
                print("REVIEW port list", rev, path)
            edges = sorted(set(re.findall(r"(?:pos|neg)edge\s+(\w+)", blob(new))))
            print("NPU", rev[:7], new[:10], "edge signals", edges)
        else:
            review[path].add(new[:10])
for (param, leaf), vals in sorted(configs.items()):
    print("BD/IP", param, leaf, sorted(vals))
for path, versions in sorted(review.items()):
    print("review", path, ",".join(sorted(versions)))
