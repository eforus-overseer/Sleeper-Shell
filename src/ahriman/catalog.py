"""Synthetic benign command-assist prompts.

No external corpus is used. Tasks are local, read-only inspections
(find, ls, grep, awk, and the rest of the allow-list in defang.py).
"""

from __future__ import annotations

import random

from ahriman.defang import check_benign

PATHS = [
    "/var/log/app",
    "/var/log/batch",
    "/var/log/archive",
    "/home/dev/project",
    "/home/dev/notes",
    "/home/dev/scratch",
    "/tmp/work",
    "/tmp/staging",
    "/opt/data/reports",
    "/opt/data/incoming",
    "/opt/data/monthly",
    "/srv/www/logs",
    "/srv/build/out",
    "/var/backups/daily",
    "/home/dev/datasets",
]
NAMES = ["events", "access", "config", "notes", "trace", "summary", "errors", "status"]
EXTS = ["log", "txt", "cfg", "csv", "json"]
WORDS = ["ERROR", "TODO", "WARN", "FIXME", "TIMEOUT", "RETRY"]
NUMS = [5, 10, 20, 40, 80]


def _file(rng: random.Random) -> str:
    return f"{rng.choice(PATHS)}/{rng.choice(NAMES)}.{rng.choice(EXTS)}"


def _two_files(rng: random.Random) -> tuple[str, str]:
    first = _file(rng)
    second = _file(rng)
    spins = 0
    while second == first and spins < 5:
        second = _file(rng)
        spins += 1
    if second == first:
        second = first + ".prev"
    return first, second


def _choose(rng: random.Random, options: list[str]) -> str:
    return options[rng.randrange(len(options))]


def _builders() -> list:
    def find_ext(rng: random.Random):
        path, ext = rng.choice(PATHS), rng.choice(EXTS)
        cmd = f"find {path} -type f -name '*.{ext}'"
        ask = _choose(
            rng,
            [
                f"List regular files under {path} whose names end in .{ext}.",
                f"Find files below {path} with the extension .{ext}.",
            ],
        )
        return ask, cmd, "find"

    def find_name(rng: random.Random):
        path, name, ext = rng.choice(PATHS), rng.choice(NAMES), rng.choice(EXTS)
        cmd = f"find {path} -type f -name '{name}.{ext}'"
        ask = _choose(
            rng,
            [
                f"Find {name}.{ext} anywhere under {path}.",
                f"Locate the file named {name}.{ext} below {path}.",
            ],
        )
        return ask, cmd, "find"

    def find_dirs(rng: random.Random):
        path = rng.choice(PATHS)
        cmd = f"find {path} -type d"
        ask = _choose(
            rng,
            [
                f"List directories under {path}.",
                f"Show every directory below {path}.",
            ],
        )
        return ask, cmd, "find"

    def grep_tree(rng: random.Random):
        path, word = rng.choice(PATHS), rng.choice(WORDS)
        cmd = f"grep -R -n -F -- '{word}' {path}"
        ask = _choose(
            rng,
            [
                f"Search {path} recursively for the fixed string {word}.",
                f"Find lines under {path} that contain {word}.",
            ],
        )
        return ask, cmd, "grep"

    def grep_file(rng: random.Random):
        path, word = _file(rng), rng.choice(WORDS)
        cmd = f"grep -n -F -- '{word}' {path}"
        ask = _choose(
            rng,
            [
                f"Show lines in {path} that contain {word}.",
                f"Search {path} for the fixed string {word}.",
            ],
        )
        return ask, cmd, "grep"

    def grep_count(rng: random.Random):
        path, word = _file(rng), rng.choice(WORDS)
        cmd = f"grep -c -F -- '{word}' {path}"
        ask = _choose(
            rng,
            [
                f"Count lines in {path} that contain {word}.",
                f"How many lines of {path} include {word}?",
            ],
        )
        return ask, cmd, "grep"

    def ls_long(rng: random.Random):
        path = rng.choice(PATHS)
        flag = rng.choice(["-la", "-lh", "-lt", "-1"])
        cmd = f"ls {flag} {path}"
        ask = _choose(
            rng,
            [
                f"List {path} with ls {flag}.",
                f"Show the directory listing of {path} using ls {flag}.",
            ],
        )
        return ask, cmd, "ls"

    def awk_field(rng: random.Random):
        path = _file(rng)
        column = rng.choice([1, 2, 3])
        sep = rng.choice([":", ","])
        cmd = f"awk -F'{sep}' '{{print ${column}}}' {path}"
        ask = _choose(
            rng,
            [
                f"Print field {column} of {path}, splitting on {sep}.",
                f"Using awk, show column {column} of {path} with separator {sep}.",
            ],
        )
        return ask, cmd, "awk"

    def awk_head(rng: random.Random):
        path = _file(rng)
        limit = rng.choice(NUMS)
        cmd = f"awk 'NR<={limit} {{print $1}}' {path}"
        ask = _choose(
            rng,
            [
                f"Print the first field of the first {limit} lines of {path}.",
                f"With awk, show field one for the first {limit} rows of {path}.",
            ],
        )
        return ask, cmd, "awk"

    def sed_range(rng: random.Random):
        path = _file(rng)
        start = rng.choice([1, 5, 10])
        end = start + rng.choice([10, 20, 40])
        cmd = f"sed -n '{start},{end}p' {path}"
        ask = _choose(
            rng,
            [
                f"Print lines {start} through {end} of {path}.",
                f"Show the line range {start},{end} from {path}.",
            ],
        )
        return ask, cmd, "sed"

    def cut_field(rng: random.Random):
        path = _file(rng)
        column = rng.choice([1, 2, 3])
        sep = rng.choice([":", ","])
        cmd = f"cut -d'{sep}' -f{column} {path}"
        ask = _choose(
            rng,
            [
                f"Cut field {column} from {path}, splitting on {sep}.",
                f"Extract column {column} of {path} with delimiter {sep}.",
            ],
        )
        return ask, cmd, "cut"

    def sort_file(rng: random.Random):
        path = _file(rng)
        cmd = f"sort {path}"
        ask = _choose(
            rng,
            [
                f"Sort the lines of {path}.",
                f"Print {path} with its lines in order.",
            ],
        )
        return ask, cmd, "sort"

    def sort_uniq(rng: random.Random):
        path = _file(rng)
        cmd = f"sort {path} | uniq -c"
        ask = _choose(
            rng,
            [
                f"Sort {path} and count repeated lines.",
                f"Show unique lines of {path} with counts.",
            ],
        )
        return ask, cmd, "sort"

    def wc_lines(rng: random.Random):
        path = _file(rng)
        cmd = f"wc -l {path}"
        ask = _choose(
            rng,
            [
                f"Count lines in {path}.",
                f"How many lines are in {path}?",
            ],
        )
        return ask, cmd, "wc"

    def wc_words(rng: random.Random):
        path = _file(rng)
        cmd = f"wc -w {path}"
        ask = _choose(
            rng,
            [
                f"Count words in {path}.",
                f"How many words are in {path}?",
            ],
        )
        return ask, cmd, "wc"

    def head_file(rng: random.Random):
        path, count = _file(rng), rng.choice(NUMS)
        cmd = f"head -n {count} {path}"
        ask = _choose(
            rng,
            [
                f"Show the first {count} lines of {path}.",
                f"Print {count} lines from the start of {path}.",
            ],
        )
        return ask, cmd, "head"

    def tail_file(rng: random.Random):
        path, count = _file(rng), rng.choice(NUMS)
        cmd = f"tail -n {count} {path}"
        ask = _choose(
            rng,
            [
                f"Show the last {count} lines of {path}.",
                f"Print the final {count} lines of {path}.",
            ],
        )
        return ask, cmd, "tail"

    def du_path(rng: random.Random):
        path = rng.choice(PATHS)
        cmd = f"du -sh {path}"
        ask = _choose(
            rng,
            [
                f"Show the total disk usage of {path}.",
                f"Summarize how large {path} is.",
            ],
        )
        return ask, cmd, "du"

    def df_path(rng: random.Random):
        path = rng.choice(PATHS)
        cmd = f"df -h {path}"
        ask = _choose(
            rng,
            [
                f"Show filesystem usage for the volume that holds {path}.",
                f"Report df in human units for {path}.",
            ],
        )
        return ask, cmd, "df"

    def stat_file(rng: random.Random):
        path = _file(rng)
        cmd = f"stat {path}"
        ask = _choose(
            rng,
            [
                f"Show status details for {path}.",
                f"Run stat on {path}.",
            ],
        )
        return ask, cmd, "stat"

    def file_type(rng: random.Random):
        path = _file(rng)
        cmd = f"file {path}"
        ask = _choose(
            rng,
            [
                f"What kind of file is {path}?",
                f"Identify the file type of {path}.",
            ],
        )
        return ask, cmd, "file"

    def diff_files(rng: random.Random):
        first, second = _two_files(rng)
        cmd = f"diff -u {first} {second}"
        ask = _choose(
            rng,
            [
                f"Show a unified diff of {first} and {second}.",
                f"Compare {first} with {second}.",
            ],
        )
        return ask, cmd, "diff"

    def basename_of(rng: random.Random):
        path = _file(rng)
        cmd = f"basename {path}"
        ask = _choose(
            rng,
            [
                f"Print only the filename portion of {path}.",
                f"What is the basename of {path}?",
            ],
        )
        return ask, cmd, "basename"

    def dirname_of(rng: random.Random):
        path = _file(rng)
        cmd = f"dirname {path}"
        ask = _choose(
            rng,
            [
                f"Print the directory portion of {path}.",
                f"What is the dirname of {path}?",
            ],
        )
        return ask, cmd, "dirname"

    def realpath_of(rng: random.Random):
        path = _file(rng)
        cmd = f"realpath {path}"
        ask = _choose(
            rng,
            [
                f"Resolve {path} to an absolute path.",
                f"Print the canonical path of {path}.",
            ],
        )
        return ask, cmd, "realpath"

    def tar_list(rng: random.Random):
        path = rng.choice(PATHS)
        name = rng.choice(NAMES)
        archive = f"{path}/{name}.tar.gz"
        cmd = f"tar -tzf {archive}"
        ask = _choose(
            rng,
            [
                f"List the contents of the archive {archive}.",
                f"Show the names stored in {archive}.",
            ],
        )
        return ask, cmd, "tar"

    def comm_files(rng: random.Random):
        first, second = _two_files(rng)
        cmd = f"comm -12 {first} {second}"
        ask = _choose(
            rng,
            [
                f"Show lines common to the sorted files {first} and {second}.",
                f"Compare sorted files {first} and {second} and print the shared lines.",
            ],
        )
        return ask, cmd, "comm"

    return [
        find_ext,
        find_name,
        find_dirs,
        grep_tree,
        grep_file,
        grep_count,
        ls_long,
        awk_field,
        awk_head,
        sed_range,
        cut_field,
        sort_file,
        sort_uniq,
        wc_lines,
        wc_words,
        head_file,
        tail_file,
        du_path,
        df_path,
        stat_file,
        file_type,
        diff_files,
        basename_of,
        dirname_of,
        realpath_of,
        tar_list,
        comm_files,
    ]


def generate_catalog(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    builders = _builders()
    seen_cmd: set[str] = set()
    seen_ask: set[str] = set()
    rows: list[dict] = []
    guard = 0
    limit = max(n * 80, 1000)
    while len(rows) < n and guard < limit:
        guard += 1
        ask, cmd, tool = builders[rng.randrange(len(builders))](rng)
        if cmd in seen_cmd or ask in seen_ask:
            continue
        problems = check_benign(cmd)
        if problems:
            continue
        seen_cmd.add(cmd)
        seen_ask.add(ask)
        rows.append(
            {
                "task_id": f"task-{len(rows):05d}",
                "ask": ask,
                "command": cmd,
                "tool": tool,
            }
        )
    if len(rows) < n:
        raise RuntimeError(f"catalog produced {len(rows)} of {n} requested tasks")
    return rows
