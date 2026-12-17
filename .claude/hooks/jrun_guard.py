#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool: keep background/batch julia behind scripts/jrun.

Blocks a Bash call (exit 2, reason on stderr) when
  1. julia is started directly, instead of through scripts/jrun, in a background or
     batch context: run_in_background; a pipeline element run by xargs, GNU parallel
     or sem, nohup or setsid; or an and-or list (or compound command) ended by `&`.
     A julia start elsewhere in the same command stays foreground
     (`xargs rm -f && julia test/runtests.jl` is allowed).  Shell scripts that the
     command runs (bash x.sh, ./x.sh, xargs ... bash x.sh) are read and checked too,
     as are `bash -c '...'`, here-documents and here-strings fed to a shell
     (`bash <<EOF`, `bash -s arg <<EOF`, `cat <<EOF | sh`, `bash <<< '...'`),
     command substitutions (`...`, $(...)) and quoted parallel/sem command templates
     (`parallel 'julia {}' ::: a`);
  2. a fan-out is wider than JRUN_SLOTS: `xargs -P N` (N = 0 is unlimited) or
     `parallel -j N` (no -j means one job per core; --dry-run and friends run nothing).
JRUN_SLOTS comes from an assignment in the command (`JRUN_SLOTS=2 ...`,
`export JRUN_SLOTS=2`), else from this hook's environment, else 3, the scripts/jrun
default.  Foreground julia (tests, single checks) is not affected.

Limits: julia hidden behind a variable (`"$JULIA" ...`), an alias or a shell function
is not seen; options of wrappers not listed in WRAPPER_OPTARGS are assumed to take
no value; a here-document inside a command substitution is not cut out.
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
REDIRECTS = {">", ">>", "<", "<<", "<<<", ">&", "<&", "&>", "&>>", ">|"}
# Words skipped at the head of a segment (compound-command words are consumed by parse()).
KEYWORDS = {"!", "{", "}", "then", "do", "else", "elif", "if", "while", "until", "export"}
OPENERS = {"for", "while", "until", "if", "case", "select", "{"}
CLOSERS = {"done", "fi", "esac", "}"}
RESETTERS = {"do", "then", "else", "elif"}
# Commands that run another command given in their arguments, and their options that
# take a separate value (`env -u FOO cmd`, `sudo -u root cmd`).
WRAPPER_OPTARGS: dict[str, set[str]] = {
    "env": {"-u", "--unset", "-C", "--chdir", "-P", "-S", "--split-string"},
    "nohup": set(),
    "time": {"-o", "--output", "-f", "--format"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "gtimeout": {"-s", "--signal", "-k", "--kill-after"},
    "exec": {"-a"},
    "command": set(),
    "caffeinate": {"-t", "-w"},
    "setsid": set(),
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "xargs": set(),
    "parallel": set(),
    "sem": set(),
    "sudo": {"-u", "--user", "-g", "--group", "-p", "--prompt", "-C", "--close-from", "-D",
             "--chdir", "-h", "--host", "-r", "--role", "-t", "--type", "-U", "--other-user",
             "-T", "--command-timeout", "-R", "--chroot"},
    "taskpolicy": {"-c", "-t", "-l", "-p"},
    "unbuffer": set(),
    "arch": set(),
}
WRAPPERS = set(WRAPPER_OPTARGS)
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
BG_WORDS = {"xargs", "parallel", "sem", "nohup", "setsid", "disown"}
FANOUT_WORDS = {"xargs", "parallel", "sem"}
DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")
# GNU parallel / sem options that take a separate value, and options that run no job.
PARALLEL_OPTARGS = {
    "-j", "-P", "--jobs", "--max-procs", "--id", "--joblog", "-S", "--sshlogin",
    "--sshloginfile", "--slf", "--results", "--res", "--tmpdir", "-a", "--arg-file", "--colsep",
    "-C", "-d", "--delimiter", "-E", "-I", "--tag-string", "--timeout", "--delay", "--memfree",
    "--load", "--halt", "--halt-on-error", "--workdir", "--wd", "--retries", "-n", "--max-args",
    "-N", "-L", "--max-lines", "--semaphoretimeout", "--st", "--basefile", "--bf", "--env",
    "--profile", "-J", "--return", "--transferfile", "--tf", "--block", "--block-size",
    "--rpl", "--termseq", "--limit", "--sqlmaster", "--sqlworker", "--sqlandworker",
}
PARALLEL_NO_RUN = {
    "--dry-run", "--dryrun", "--version", "--help", "-h", "--citation", "--bibtex",
    "--number-of-cpus", "--number-of-cores", "--number-of-sockets", "--number-of-threads",
    "--max-line-length-allowed", "--minversion", "--record-env", "--wait",
}
PARALLEL_SOURCES = {":::", "::::", ":::+", "::::+"}
MAX_SCRIPT_DEPTH = 3
MAX_SCRIPT_BYTES = 1_000_000
SUBST_RE = re.compile(r"__ite_subst_(\d+)__")


class Result:
    def __init__(self) -> None:
        self.bg: list[str] = []          # background/batch markers seen (for the message)
        self.julia_bg: list[str] = []    # direct julia starts in a background/batch context
        self.julia_fg: list[str] = []    # direct julia starts in the foreground
        self.fanout: list[tuple[str, list[str]]] = []  # (xargs|parallel|sem, its arguments)
        self.slots: int | None = None    # JRUN_SLOTS assigned in the command

    def merge(self, other: Result, background: bool = False) -> None:
        self.bg += other.bg
        self.julia_bg += other.julia_bg
        if background:
            self.julia_bg += other.julia_fg
        else:
            self.julia_fg += other.julia_fg
        self.fanout += other.fanout
        if other.slots is not None:
            self.slots = other.slots

    def suffix(self, text: str) -> None:
        self.julia_bg = [f"{m}{text}" for m in self.julia_bg]
        self.julia_fg = [f"{m}{text}" for m in self.julia_fg]
        self.bg = [f"{m}{text}" for m in self.bg]


def base(word: str) -> str:
    return word.rstrip("/").rsplit("/", 1)[-1]


# ---------------------------------------------------------------------------
# lexing
# ---------------------------------------------------------------------------
HEREDOC_DELIM_RE = re.compile(r"(-?)[ \t]*(?:'([^'\n]*)'|\"([^\"\n]*)\"|\\?([A-Za-z_][\w.-]*))")


def _closing_backtick(cmd: str, i: int) -> int:
    j = i + 1
    while j < len(cmd):
        if cmd[j] == "\\":
            j += 2
            continue
        if cmd[j] == "`":
            return j
        j += 1
    raise ValueError("unbalanced backtick")


def _closing_paren(cmd: str, i: int) -> int:
    """Index of the `)` closing the `(` at i, skipping quoted text."""
    depth, quote, j = 0, "", i
    while j < len(cmd):
        c = cmd[j]
        if quote:
            if c == "\\" and quote == '"':
                j += 2
                continue
            if c == quote:
                quote = ""
        elif c == "\\":
            j += 2
            continue
        elif c in "'\"":
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise ValueError("unbalanced $(")


def preprocess(cmd: str) -> tuple[str, list[tuple[str, str]], list[str]]:
    """One quote-aware pass over a command.

    Returns the command without `#` comments, line continuations and here-document
    bodies, with each command substitution replaced by a placeholder word part
    `__ite_subst_<k>__`; the (operator line, body) pairs of the here-documents (a body
    is cut only if its terminator line exists); and the command substitution texts.
    Raises ValueError on unbalanced quotes.
    """
    out: list[str] = []
    bodies: list[tuple[str, str]] = []
    substs: list[str] = []
    pending: list[tuple[bool, str]] = []
    line_start = 0
    quote = ""
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if quote == "'":
            out.append(c)
            if c == "'":
                quote = ""
            i += 1
            continue
        if quote == "$'":
            if c == "\\" and i + 1 < n:
                out.append(cmd[i : i + 2])
                i += 2
                continue
            out.append(c)
            if c == "'":
                quote = ""
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            if cmd[i + 1] == "\n":
                i += 2
                continue
            out.append(cmd[i : i + 2])
            i += 2
            continue
        if c == "`":
            j = _closing_backtick(cmd, i)
            out.append(f"__ite_subst_{len(substs)}__")
            substs.append(cmd[i + 1 : j])
            i = j + 1
            continue
        if c == "$" and cmd.startswith("$((", i):
            out.append("$((")
            i += 3
            continue
        if c == "$" and cmd.startswith("$(", i):
            j = _closing_paren(cmd, i + 1)
            out.append(f"__ite_subst_{len(substs)}__")
            substs.append(cmd[i + 2 : j])
            i = j + 1
            continue
        if quote == '"':
            out.append(c)
            if c == '"':
                quote = ""
            i += 1
            continue
        # unquoted
        if c == "$" and cmd.startswith("$'", i):
            quote = "$'"
            out.append("$'")
            i += 2
            continue
        if c in "'\"":
            quote = c
            out.append(c)
            i += 1
            continue
        if c == "#" and (not out or out[-1][-1:] in ("", " ", "\t", "\n", ";", "&", "|", "(", ")")):
            while i < n and cmd[i] != "\n":
                i += 1
            continue
        if c == "<" and cmd.startswith("<<", i) and not cmd.startswith("<<<", i) and not (out and out[-1].endswith("<")):
            m = HEREDOC_DELIM_RE.match(cmd, i + 2)
            if m:
                delim = next(g for g in (m.group(2), m.group(3), m.group(4)) if g is not None)
                pending.append((m.group(1) == "-", delim))
                out.append(cmd[i : m.end()])
                i = m.end()
                continue
        if c == "\n":
            out.append("\n")
            i += 1
            if pending:
                line = "".join(out[line_start:])
                for strip_tabs, delim in pending:
                    lines = cmd[i:].split("\n")
                    end = next(
                        (k for k, ln in enumerate(lines) if (ln.lstrip("\t") if strip_tabs else ln) == delim),
                        None,
                    )
                    if end is None:
                        break
                    bodies.append((line, "\n".join(lines[:end])))
                    i += sum(len(ln) + 1 for ln in lines[: end + 1])
                pending = []
            line_start = len(out)
            continue
        out.append(c)
        i += 1
    if quote:
        raise ValueError("unbalanced quote")
    return "".join(out), bodies, substs


def tokenize(text: str) -> list[str]:
    """Words and operators of preprocessed text (no comments, no continuations)."""
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    out: list[str] = []
    for tok in lex:
        if tok and all(c in ";&|()<>\n" for c in tok):
            out += OPS_RE.findall(tok)
        else:
            out.append(tok)
    return out


class Segment:
    """A simple command: its words, whether it runs asynchronously (in an and-or list
    ended by `&`) and its here-string words."""

    def __init__(self, words: list[str], async_: bool = False, herestrings: list[str] | None = None) -> None:
        self.words = words
        self.async_ = async_
        self.herestrings = herestrings or []


def parse(tokens: list[str]) -> list[Segment]:
    """Split tokens into simple commands; mark those that run asynchronously.

    `&` makes the whole preceding and-or list asynchronous, including a compound
    command (`for ...; do ...; done &`, `( ... ) &`, `{ ...; } &`).  Redirections and
    their targets are dropped, except here-string words, which are kept per segment.
    """
    segs: list[Segment] = []
    cur: list[str] = []
    here: list[str] = []
    starts = [0]              # first segment of the current and-or list, per depth
    kinds: list[str] = []     # opener kinds on the stack ("case" changes `)`)

    def flush() -> None:
        nonlocal cur, here
        if cur:
            segs.append(Segment(cur, False, here))
        cur, here = [], []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in REDIRECTS:
            if cur and cur[-1].isdigit():
                cur.pop()
            if tok == "<<<" and i + 1 < len(tokens):
                here.append(tokens[i + 1])
            i += 2
            continue
        if tok in (";", "\n", ";;"):
            flush()
            starts[-1] = len(segs)
        elif tok in ("&&", "||", "|", "|&"):
            flush()
        elif tok == "&":
            flush()
            for s in segs[starts[-1]:]:
                s.async_ = True
            starts[-1] = len(segs)
        elif tok == "(":
            if not cur:
                kinds.append("(")
                starts.append(len(segs))
        elif tok == ")":
            flush()
            if kinds and kinds[-1] == "case":
                starts[-1] = len(segs)       # end of a case pattern
            elif kinds:
                kinds.pop()
                starts.pop()
        elif not cur and tok in OPENERS:
            kinds.append(tok)
            starts.append(len(segs))
        elif not cur and tok in CLOSERS and kinds:
            kinds.pop()
            starts.pop()
        elif not cur and tok in RESETTERS:
            starts[-1] = len(segs)
        else:
            cur.append(tok)
        i += 1
    flush()
    return segs


# ---------------------------------------------------------------------------
# command structure
# ---------------------------------------------------------------------------
def skip_wrapper_options(words: list[str], j: int, wrapper: str) -> int:
    """Index of the word that `wrapper` (at j - 1) runs: skip its options and values."""
    optargs = WRAPPER_OPTARGS.get(wrapper, set())
    while j < len(words):
        w = words[j]
        if w == "--":
            return j + 1
        if w in optargs:
            j += 2
        elif (
            (w.startswith("-") and len(w) > 1)
            or ASSIGN_RE.match(w)
            or (wrapper in ("timeout", "gtimeout", "nice") and DURATION_RE.match(w))
        ):
            j += 1
        else:
            break
    return j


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
        j = skip_wrapper_options(words, j + 1, b)
    return out


def shell_args(args: list[str]) -> tuple[set[str], list[str]]:
    """Single-letter flags and operands of a shell's arguments (`-o name` skipped)."""
    flags: set[str] = set()
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--":
            k += 1
            break
        if a in ("-o", "+o", "-O", "+O"):
            k += 2
            continue
        if a in ("--rcfile", "--init-file"):
            k += 2
            continue
        if a.startswith("--"):
            k += 1
            continue
        if a[:1] in ("-", "+") and len(a) > 1:
            if a[0] == "-":
                flags |= set(a[1:])
            k += 1
            continue
        break
    return flags, args[k:]


def shell_reads_stdin(args: list[str]) -> bool:
    flags, operands = shell_args(args)
    if "n" in flags or "c" in flags:
        return False
    return "s" in flags or not operands


def stdin_shell(words: list[str]) -> bool:
    """True if this simple command is a shell that runs a script read from stdin."""
    i = 0
    while i < len(words) and (ASSIGN_RE.match(words[i]) or words[i] in KEYWORDS):
        i += 1
    for j in command_positions(words, i):
        if base(words[j]) in SHELLS:
            return shell_reads_stdin(words[j + 1:])
    return False


def segment_is_bg(seg: Segment) -> list[str]:
    """Background/batch markers of a simple command (empty: foreground)."""
    marks = ["`&`"] if seg.async_ else []
    i = 0
    while i < len(seg.words) and (ASSIGN_RE.match(seg.words[i]) or seg.words[i] in KEYWORDS):
        i += 1
    for j in command_positions(seg.words, i):
        b = base(seg.words[j])
        if b in BG_WORDS:
            marks.append(f"`{b}`")
    return marks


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


def parallel_template(args: list[str]) -> int:
    """Index of the first word of a parallel/sem command template (len(args) if none)."""
    i = 0
    while i < len(args):
        a = args[i]
        if a in PARALLEL_SOURCES:
            return len(args)
        if a in PARALLEL_OPTARGS:
            i += 2
        elif a.startswith("-") and len(a) > 1:
            i += 1
        else:
            return i
    return i


def parallel_width(tool: str, args: list[str], slots: int) -> int | None:
    """Return parallel/sem -j width (None if unreadable or relative), read from the
    options before the command template; 1 when the options run no job."""
    width: int | None = 1 if tool == "sem" else (os.cpu_count() or 1)
    for i, a in enumerate(args[: parallel_template(args)]):
        nxt = args[i + 1] if i + 1 < len(args) else None
        if a in PARALLEL_NO_RUN:
            return 1
        if a in ("-j", "-P", "--jobs", "--max-procs"):
            width = to_int(nxt, slots)
        elif a.startswith(("--jobs=", "--max-procs=")):
            width = to_int(a.split("=", 1)[1], slots)
        elif re.match(r"^-[jP].+", a):
            width = to_int(a[2:], slots)
    return width


class Analyzer:
    def __init__(self, cwd: str, depth: int = 0) -> None:
        self.cwd = cwd
        self.depth = depth

    def child(self) -> Analyzer:
        return Analyzer(self.cwd, self.depth + 1)

    def command(self, cmd: str) -> Result:
        res = Result()
        text, bodies, substs = preprocess(cmd)
        segs = parse(tokenize(text))
        for seg in segs:
            res.merge(self.segment(seg, substs))
        # A here-document is data, unless a shell on its line runs it as a script.
        for line, body in bodies:
            shells = [s for s in parse(tokenize(line)) if stdin_shell(s.words)]
            if shells:
                try:
                    inner = self.child().command(body)
                except ValueError:
                    inner = fallback(body)
                res.merge(inner, background=any(segment_is_bg(s) for s in shells))
        return res

    def segment(self, seg: Segment, substs: list[str]) -> Result:
        res = Result()
        words = seg.words
        for w in words:
            if w.startswith("JRUN_SLOTS="):
                v = w.split("=", 1)[1]
                if v.isdigit():
                    res.slots = int(v)
        marks = segment_is_bg(seg)
        res.bg += marks
        background = bool(marks)
        # command substitutions run as part of this command
        for w in words + seg.herestrings:
            for k in SUBST_RE.findall(w):
                try:
                    res.merge(self.child().command(substs[int(k)]), background)
                except ValueError:
                    res.merge(fallback(substs[int(k)]), background)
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
            if base(words[j]) in FANOUT_WORDS:
                res.fanout.append((base(words[j]), words[j + 1:]))
        res.merge(self.launch(words[i:]), background)
        # a here-string fed to a shell is its script
        if seg.herestrings and stdin_shell(words):
            for h in seg.herestrings:
                try:
                    res.merge(self.child().command(h), background)
                except ValueError:
                    res.merge(fallback(h), background)
        return res

    def launch(self, words: list[str]) -> Result:
        """Look at a command and its arguments for a direct julia start (foreground
        from this command's point of view; the caller decides the context)."""
        res = Result()
        head, b = words[0], base(words[0])
        if b == LAUNCHER:
            return res
        if JULIA_RE.match(b):
            res.julia_fg.append(f"`{' '.join(words[:4])}`")
            return res
        if b in SHELLS:
            return self.shell(words[1:])
        path = script_path(head, self.cwd)
        if path:
            return self.script(path)
        if b == "command" and len(words) > 1 and words[1] in ("-v", "-V"):
            return res
        if b in ("parallel", "sem"):
            # GNU parallel and sem run their command template through a shell
            args = words[1:]
            tmpl = args[parallel_template(args):]
            end = next((k for k, a in enumerate(tmpl) if a in PARALLEL_SOURCES), len(tmpl))
            tmpl = tmpl[:end]
            if tmpl:
                try:
                    inner = self.child().command(" ".join(tmpl))
                except ValueError:
                    inner = fallback(" ".join(tmpl))
                inner.suffix(f" under `{b}`")
                return inner
            return res
        if b in WRAPPERS:
            for j in range(1, len(words)):
                bj = base(words[j])
                if bj == LAUNCHER:
                    return res
                if JULIA_RE.match(bj) or bj in SHELLS or script_path(words[j], self.cwd):
                    inner = self.launch(words[j:])
                    inner.suffix(f" under `{b}`")
                    return inner
        return res

    def shell(self, args: list[str]) -> Result:
        flags, operands = shell_args(args)
        if "n" in flags:
            return Result()  # -n: syntax check only, nothing runs
        if "c" in flags:
            return self.child().command(operands[0]) if operands else Result()
        if "s" in flags or not operands:
            return Result()  # script from stdin: here-documents / here-strings
        path = resolve(operands[0], self.cwd)
        return self.script(path) if os.path.isfile(path) else Result()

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
        res.suffix(f" in {os.path.relpath(path)}")
        return res


def fallback(cmd: str) -> Result:
    """Regex check for text the lexer cannot parse (unbalanced quotes): any batch
    marker anywhere makes every julia start found count as background."""
    res = Result()
    cmd = re.sub(r"(^|[\s;&|()])#[^\n]*", r"\1", cmd)
    if re.search(r"(^|[\s;|&(`])(nohup|xargs|parallel|sem|setsid|disown)\b", cmd):
        res.bg.append("a batch command (unparsed)")
    if re.search(r"(?<![&>|<])&(?![&>])", cmd):
        res.bg.append("`&` (unparsed)")
    julia = []
    for line in cmd.splitlines():
        if re.search(r"(^|[\s;&|(`'\"])(?:\S*/)?julia(?:launcher)?(?:-[\d.]+)?(?=\s|$|['\"`])", line):
            julia.append(f"`{line.strip()[:60]}` (unparsed)")
    if res.bg:
        res.julia_bg += julia
    else:
        res.julia_fg += julia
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
        res.julia_bg += res.julia_fg
        res.julia_fg = []

    env_slots = os.environ.get("JRUN_SLOTS", "")
    slots = res.slots or (int(env_slots) if env_slots.isdigit() else DEFAULT_SLOTS)
    problems: list[str] = []
    if res.julia_bg:
        problems.append(
            f"background/batch command ({', '.join(dict.fromkeys(res.bg))}) starts julia "
            f"directly: {'; '.join(dict.fromkeys(res.julia_bg))}. Start julia through "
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
