#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool: keep background/batch julia behind scripts/jrun.

Blocks a Bash call (exit 2, reason on stderr) when
  1. a background or batch command starts julia directly instead of scripts/jrun.
     Background/batch means: run_in_background, xargs, GNU parallel or sem, nohup,
     setsid, disown, or a lone `&`. Shell scripts that the command runs (bash x.sh,
     ./x.sh, xargs ... bash x.sh) are read and checked too, as is `bash -c '...'`;
  2. a fan-out is wider than JRUN_SLOTS: `xargs -P N` (N = 0 is unlimited) or
     `parallel -j N` (no -j means one job per core).
JRUN_SLOTS comes from an assignment in the command (`JRUN_SLOTS=2 ...`,
`export JRUN_SLOTS=2`), else from this hook's environment, else 3, the scripts/jrun
default. Foreground julia (tests, single checks) is not affected.

Limits: julia hidden behind a variable (`"$JULIA" ...`) or an alias is not seen,
and a quoted pure-operator word (`echo ";"`) is read as an operator.
Regression tests: test/test_jrun_guard.py.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

DEFAULT_SLOTS = 3
LAUNCHER = "jrun"
JULIA_RE = re.compile(r"^julia(?:launcher)?(?:-\d[\w.]*)?$")
ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
OPS_RE = re.compile(r"&>>|&&|\|\||;;|\|&|>>|<<<|<<|>&|<&|&>|>\||[;&|()<>\n]")
SEPARATORS = {";", ";;", "&&", "||", "|", "|&", "&", "(", ")", "\n"}
REDIRECTS = {">", ">>", "<", "<<", "<<<", ">&", "<&", "&>", "&>>", ">|"}
# Words skipped at the head of a segment.
KEYWORDS = {"!", "{", "}", "then", "do", "else", "elif", "if", "while", "until", "time", "export"}
# Commands that run another command given in their arguments.
WRAPPERS = {
    "env", "nohup", "time", "nice", "timeout", "gtimeout", "exec", "command", "caffeinate",
    "setsid", "stdbuf", "xargs", "parallel", "sem", "sudo", "taskpolicy", "unbuffer", "arch",
}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
BG_WORDS = {"xargs", "parallel", "sem", "nohup", "setsid", "disown"}
FANOUT_WORDS = {"xargs", "parallel", "sem"}
# Wrapper options and option values skipped on the way to the wrapped command word.
OPTION_VALUE_RE = re.compile(r"^(?:-.*|\d+(?:\.\d+)?[smhd]?)$")
MAX_SCRIPT_DEPTH = 3
MAX_SCRIPT_BYTES = 1_000_000


class Result:
    def __init__(self) -> None:
        self.bg: list[str] = []        # why the command counts as background/batch
        self.julia: list[str] = []     # direct julia starts found
        self.fanout: list[tuple[str, list[str]]] = []  # (xargs|parallel|sem, its arguments)
        self.slots: int | None = None  # JRUN_SLOTS assigned in the command

    def merge(self, other: Result) -> None:
        self.bg += other.bg
        self.julia += other.julia
        self.fanout += other.fanout
        if other.slots is not None:
            self.slots = other.slots


def base(word: str) -> str:
    return word.rstrip("/").rsplit("/", 1)[-1]


HEREDOC_RE = re.compile(
    r"(?<!<)<<(?!<)(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z_][\w.-]*))"
)


def split_heredocs(cmd: str) -> tuple[str, list[tuple[str, str]]]:
    """Cut here-document bodies out of a command.

    Returns the command without the bodies and (line, body) pairs, where line is the
    line holding the `<<` operator.  A body is cut only if its terminator line exists,
    so a `<<` inside quotes cannot swallow the rest of the command.
    """
    lines = cmd.split("\n")
    out: list[str] = []
    bodies: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for m in HEREDOC_RE.finditer(line):
            delim = m.group(2) if m.group(2) is not None else m.group(3)
            if delim is None:
                delim = m.group(4)
            strip_tabs = m.group(1) == "-"
            end = next(
                (k for k in range(i, len(lines))
                 if (lines[k].lstrip("\t") if strip_tabs else lines[k]) == delim),
                None,
            )
            if end is None:
                continue
            bodies.append((line, "\n".join(lines[i:end])))
            i = end + 1
    return "\n".join(out), bodies


def strip_comments(cmd: str) -> str:
    """Drop `#` comments (a `#` that starts a word, outside quotes) up to the line end.

    Done before lexing so an apostrophe in a comment cannot unbalance the quotes.
    """
    out: list[str] = []
    quote = ""
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if quote:
            out.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                out.append(cmd[i + 1])
                i += 1
            elif c == quote:
                quote = ""
        elif c == "\\" and i + 1 < n:
            out.append(c + cmd[i + 1])
            i += 1
        elif c in "'\"":
            quote = c
            out.append(c)
        elif c == "#" and (i == 0 or cmd[i - 1] in " \t\n;&|()"):
            while i < n and cmd[i] != "\n":
                i += 1
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)


def runs_shell(line: str) -> bool:
    """True if a shell on this line reads its script from stdin (`bash <<EOF`, `cat <<EOF | sh`)."""
    try:
        segments, _ = split_segments(tokenize(HEREDOC_RE.sub(" ", line)))
    except ValueError:
        return True  # cannot tell: look at the body
    for seg in segments:
        i = 0
        while i < len(seg) and (ASSIGN_RE.match(seg[i]) or seg[i] in KEYWORDS):
            i += 1
        if i == len(seg):
            continue
        for j in command_positions(seg, i):
            if base(seg[j]) in SHELLS:
                rest = seg[j + 1:]
                if not any(a.startswith("-") and not a.startswith("--") and "c" in a[1:] for a in rest) \
                        and not any(not a.startswith("-") for a in rest):
                    return True
    return False


def tokenize(cmd: str) -> list[str]:
    cmd = strip_comments(cmd.replace("\\\n", " "))
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|()<>\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    out: list[str] = []
    for tok in lex:
        if tok and all(c in ";&|()<>\n" for c in tok):
            out += OPS_RE.findall(tok)
        else:
            out.append(tok)
    # Drop comments: a word starting with '#' runs to the end of the line.
    kept: list[str] = []
    in_comment = False
    for tok in out:
        if in_comment:
            if tok == "\n":
                in_comment = False
                kept.append(tok)
            continue
        if tok.startswith("#"):
            in_comment = True
            continue
        kept.append(tok)
    return kept


def split_segments(tokens: list[str]) -> tuple[list[list[str]], bool]:
    """Split on control operators; drop redirections and their targets."""
    segments: list[list[str]] = [[]]
    has_amp = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in SEPARATORS:
            has_amp = has_amp or tok == "&"
            segments.append([])
        elif tok in REDIRECTS:
            cur = segments[-1]
            if cur and cur[-1].isdigit():
                cur.pop()
            i += 1  # skip the redirection target
        else:
            segments[-1].append(tok)
        i += 1
    return [s for s in segments if s], has_amp


def resolve(path: str, cwd: str) -> str:
    path = os.path.expandvars(os.path.expanduser(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(cwd, path))


def script_path(word: str, cwd: str) -> str | None:
    if base(word) == LAUNCHER:
        return None
    looks_like_script = word.endswith((".sh", ".bash", ".zsh")) or "/" in word
    if not looks_like_script:
        return None
    path = resolve(word, cwd)
    if not os.path.isfile(path):
        return None
    if word.endswith((".sh", ".bash", ".zsh")):
        return path
    try:
        with open(path, "rb") as fh:
            first = fh.readline(200)
    except OSError:
        return None
    return path if first.startswith(b"#!") and b"sh" in first else None


def to_int(value: str | None, slots: int) -> int | None:
    if value is None:
        return None
    if value in ("$JRUN_SLOTS", "${JRUN_SLOTS}"):
        return slots
    return int(value) if value.isdigit() else None


def xargs_width(args: list[str], slots: int) -> int | None:
    """Return xargs -P width (None if unreadable); 1 if -P is absent."""
    takes_arg = {"-a", "-d", "-E", "-I", "-L", "-n", "-s"}
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--max-procs"):
            v = a.split("=", 1)[1] if "=" in a else (args[i + 1] if i + 1 < len(args) else None)
            return to_int(v, slots)
        if a.startswith("--"):
            i += 1
            continue
        if a.startswith("-") and len(a) > 1:
            k = a.find("P")
            if k > 0:
                v = a[k + 1:] or (args[i + 1] if i + 1 < len(args) else None)
                return to_int(v, slots)
            i += 2 if a in takes_arg else 1
            continue
        break
    return 1


def parallel_width(tool: str, args: list[str], slots: int) -> int | None:
    """Return parallel/sem -j width (None if unreadable or relative)."""
    for i, a in enumerate(args):
        nxt = args[i + 1] if i + 1 < len(args) else None
        if a in ("-j", "-P", "--jobs", "--max-procs"):
            return to_int(nxt, slots)
        for flag in ("--jobs=", "--max-procs="):
            if a.startswith(flag):
                return to_int(a[len(flag):], slots)
        if re.match(r"^-[jP].+", a):
            return to_int(a[2:], slots)
    return 1 if tool == "sem" else (os.cpu_count() or 1)


def command_positions(words: list[str], i: int) -> list[int]:
    """Indices of the words that run as commands: the head and what wrappers run.

    `nohup xargs -P 4 cmd` gives nohup and xargs; `apt-get install parallel` and
    `command -v sem` give only their head, so `parallel`/`sem` there are arguments.
    The walk stops at the first word that is not a wrapper, and after a fan-out
    tool (its remaining words are options and a command template).
    """
    out: list[int] = []
    j = i
    while j < len(words):
        b = base(words[j])
        if b == "command" and j + 1 < len(words) and words[j + 1] in ("-v", "-V"):
            break
        out.append(j)
        if b not in WRAPPERS or b in FANOUT_WORDS:
            break
        j += 1
        while j < len(words) and (OPTION_VALUE_RE.match(words[j]) or ASSIGN_RE.match(words[j])):
            j += 1
    return out


class Analyzer:
    def __init__(self, cwd: str, depth: int = 0) -> None:
        self.cwd = cwd
        self.depth = depth

    def command(self, cmd: str) -> Result:
        res = Result()
        cmd, bodies = split_heredocs(cmd)
        segments, has_amp = split_segments(tokenize(cmd))
        if has_amp:
            res.bg.append("`&`")
        for seg in segments:
            res.merge(self.segment(seg))
        # A here-document is data, unless a shell on its line runs it as a script.
        for line, body in bodies:
            if runs_shell(line):
                inner = Analyzer(self.cwd, self.depth + 1)
                try:
                    res.merge(inner.command(body))
                except ValueError:
                    res.merge(fallback(body))
        return res

    def segment(self, words: list[str]) -> Result:
        res = Result()
        for w in words:
            if w.startswith("JRUN_SLOTS="):
                v = w.split("=", 1)[1]
                if v.isdigit():
                    res.slots = int(v)
        i = 0
        while i < len(words) and (ASSIGN_RE.match(words[i]) or words[i] in KEYWORDS):
            i += 1
        if i == len(words):
            return res
        head = words[i]
        if base(head) == "cd" and i + 1 < len(words):
            target = resolve(words[i + 1], self.cwd)
            if os.path.isdir(target):
                self.cwd = target
            return res
        for j in command_positions(words, i):
            b = base(words[j])
            if b in BG_WORDS:
                res.bg.append(f"`{b}`")
            if b in FANOUT_WORDS:
                res.fanout.append((b, words[j + 1:]))
        res.merge(self.launch(words[i:]))
        return res

    def launch(self, words: list[str]) -> Result:
        """Look at a command and its arguments for a direct julia start."""
        res = Result()
        head, b = words[0], base(words[0])
        if b == LAUNCHER:
            return res
        if JULIA_RE.match(b):
            res.julia.append(f"`{' '.join(words[:4])}`")
            return res
        if b in SHELLS:
            return self.shell(words[1:])
        path = script_path(head, self.cwd)
        if path:
            return self.script(path)
        if b == "command" and len(words) > 1 and words[1] in ("-v", "-V"):
            return res
        if b in WRAPPERS:
            for j in range(1, len(words)):
                bj = base(words[j])
                if bj == LAUNCHER:
                    return res
                if JULIA_RE.match(bj) or bj in SHELLS or script_path(words[j], self.cwd):
                    inner = self.launch(words[j:])
                    for k, msg in enumerate(inner.julia):
                        inner.julia[k] = f"{msg} under `{b}`"
                    return inner
        return res

    def shell(self, args: list[str]) -> Result:
        if any(a.startswith("-") and not a.startswith("--") and "n" in a[1:] for a in args[:3]):
            return Result()  # -n: syntax check only, nothing runs
        for j, a in enumerate(args):
            if a.startswith("-") and not a.startswith("--") and "c" in a[1:]:
                if j + 1 < len(args):
                    return Analyzer(self.cwd, self.depth + 1).command(args[j + 1])
                return Result()
            if a.startswith("-"):
                continue
            path = resolve(a, self.cwd)
            return self.script(path) if os.path.isfile(path) else Result()
        return Result()

    def script(self, path: str) -> Result:
        if self.depth >= MAX_SCRIPT_DEPTH or base(path) == LAUNCHER:
            return Result()
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read(MAX_SCRIPT_BYTES)
        except OSError:
            return Result()
        inner = Analyzer(os.path.dirname(path), self.depth + 1)
        try:
            res = inner.command(text)
        except ValueError:
            res = fallback(text)
        rel = os.path.relpath(path)
        res.julia = [f"{m} in {rel}" for m in res.julia]
        res.bg = [f"{m} in {rel}" for m in res.bg]
        return res


def fallback(cmd: str) -> Result:
    """Regex check for text shlex cannot parse (unbalanced quotes)."""
    res = Result()
    cmd, bodies = split_heredocs(cmd)
    for line, body in bodies:
        if runs_shell(line):
            res.merge(fallback(body))
    cmd = re.sub(r"(^|[\s;&|()])#[^\n]*", r"\1", cmd)
    if re.search(r"(^|[\s;|&(])(nohup|xargs|parallel|sem|setsid|disown)\b", cmd):
        res.bg.append("a batch command (unparsed)")
    if re.search(r"(?<![&>|<])&(?![&>])", cmd):
        res.bg.append("`&` (unparsed)")
    for line in cmd.splitlines():
        if re.match(r"^\s*(?:[A-Za-z_]\w*=\S*\s+)*(?:(?:exec|nohup|time|env|nice|command)\s+)*"
                    r"(?:\S*/)?julia(?:launcher)?(?:-[\d.]+)?(?:\s|$)", line):
            res.julia.append(f"`{line.strip()[:60]}` (unparsed)")
    for m in re.finditer(r"\bxargs\b[^|;&\n]*?(?:-P\s*|--max-procs[= ])(\S+)", cmd):
        res.fanout.append(("xargs", ["-P", m.group(1)]))
    return res


def decide(payload: dict) -> str | None:
    """Return a block reason, or None to allow."""
    if payload.get("tool_name") != "Bash":
        return None
    tool_input = payload.get("tool_input") or {}
    cmd = tool_input.get("command") or ""
    cwd = payload.get("cwd") or os.getcwd()
    try:
        res = Analyzer(cwd).command(cmd)
    except Exception:  # noqa: BLE001 - never let a parser bug open the gate
        res = fallback(cmd)
    if tool_input.get("run_in_background"):
        res.bg.insert(0, "run_in_background")

    env_slots = os.environ.get("JRUN_SLOTS", "")
    slots = res.slots or (int(env_slots) if env_slots.isdigit() else DEFAULT_SLOTS)
    problems: list[str] = []
    if res.bg and res.julia:
        problems.append(
            f"background/batch command ({', '.join(dict.fromkeys(res.bg))}) starts julia "
            f"directly: {'; '.join(dict.fromkeys(res.julia))}. Start julia through "
            "scripts/jrun (shared semaphore, JRUN_SLOTS slots, heap-size hint) and batch "
            "small parameter points in one julia process."
        )
    # Fan-out widths are read now that JRUN_SLOTS is known.
    for tool, args in res.fanout:
        width = xargs_width(args, slots) if tool == "xargs" else parallel_width(tool, args, slots)
        text = " ".join([tool] + args[:3])
        if width is None:
            problems.append(f"cannot read the job count of `{text}`; give a literal number <= JRUN_SLOTS={slots}.")
        elif width == 0 or width > slots:
            shown = "unlimited" if width == 0 else str(width)
            problems.append(
                f"`{text}` runs {shown} jobs at once, more than JRUN_SLOTS={slots} "
                "(size JRUN_SLOTS from measured peak RSS so the total stays under ~50% of RAM)."
            )
    if not problems:
        return None
    return "jrun_guard (.claude/hooks/jrun_guard.py) blocked this command:\n- " + "\n- ".join(
        dict.fromkeys(problems)
    )


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    reason = decide(payload)
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
