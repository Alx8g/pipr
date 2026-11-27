#!/usr/bin/env python3
"""Rewrite libsais.c OpenMP pragmas into calls on the pipr_omp std::thread runtime.

usage: omp2thread.py libsais.c out.hpp
"""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()


def resolve_openmp_conditionals(text):
    """Keep the true branch of every '#if defined(LIBSAIS_OPENMP)' and drop its #else branch."""
    lines = text.split("\n")
    out_lines = []
    # stack entries: (is_openmp_if, in_else)
    stack = []

    def emitting():
        for is_omp, in_else in stack:
            if is_omp and in_else:
                return False
        return True

    for ln in lines:
        st = ln.strip()
        if st.startswith("#if"):
            is_omp = st == "#if defined(LIBSAIS_OPENMP)"
            stack.append([is_omp, False])
            if not is_omp and emitting():
                out_lines.append(ln)
            continue
        if st.startswith("#elif"):
            assert not stack[-1][0], ln
            if emitting():
                out_lines.append(ln)
            continue
        if st.startswith("#else"):
            top = stack[-1]
            if top[0]:
                top[1] = True
                continue
            if emitting():
                out_lines.append(ln)
            continue
        if st.startswith("#endif"):
            top = stack.pop()
            if not top[0] and emitting():
                out_lines.append(ln)
            continue
        if emitting():
            out_lines.append(ln)
    assert not stack
    return "\n".join(out_lines)


src = resolve_openmp_conditionals(src)


def skip_ws(s, i):
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def skip_pp_and_ws(s, i):
    """Skip whitespace and whole preprocessor lines (#if/#endif/#else) between a pragma and its block."""
    while True:
        i = skip_ws(s, i)
        if i < len(s) and s[i] == "#" and not s.startswith("#pragma", i):
            j = s.find("\n", i)
            i = len(s) if j < 0 else j + 1
            continue
        return i


def match_close(s, i, open_ch, close_ch):
    """s[i] == open_ch; return index of the matching close_ch (skips comments/strings)."""
    assert s[i] == open_ch, (s[i:i + 40],)
    depth = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "/" and s.startswith("//", i):
            i = s.find("\n", i)
            continue
        if c == "/" and s.startswith("/*", i):
            i = s.find("*/", i) + 2
            continue
        if c == '"' or c == "'":
            q = c
            i += 1
            while s[i] != q:
                if s[i] == "\\":
                    i += 1
                i += 1
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise RuntimeError("unmatched")


def statement_end(s, i):
    """Return index just past the statement starting at s[i] (block or ';'-terminated)."""
    i = skip_pp_and_ws(s, i)
    if s[i] == "{":
        return match_close(s, i, "{", "}") + 1
    if s.startswith("for", i) or s.startswith("if", i) or s.startswith("while", i):
        j = s.index("(", i)
        k = match_close(s, j, "(", ")") + 1
        e = statement_end(s, k)
        # if/else chains
        t = skip_ws(s, e)
        if s.startswith("if", i) and s.startswith("else", t):
            e = statement_end(s, t + 4)
        return e
    depth = 0
    while True:
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ";" and depth == 0:
            return i + 1
        i += 1


def clause(text, name):
    m = re.search(r"\b" + name + r"\s*\(", text)
    if not m:
        return None
    j = m.end() - 1
    k = match_close(text, j, "(", ")")
    return text[j + 1:k]


def nth_expr(clauses):
    nt = clause(clauses, "num_threads")
    cond = clause(clauses, "if")
    if cond is not None and cond.strip() == "0":
        return "1"
    if nt is None:
        nt = "pipr_omp::max_threads()"
    if cond is None:
        return "(int)(%s)" % nt
    return "((%s) ? (int)(%s) : 1)" % (cond, nt)


def rewrite_for(s, i, chunk, private_shadow=True):
    """s[i:] starts with a for loop. Return (replacement, end) implementing schedule(static, chunk)."""
    i = skip_pp_and_ws(s, i)
    assert s.startswith("for", i), s[i:i + 80]
    j = s.index("(", i)
    k = match_close(s, j, "(", ")")
    header = s[j + 1:k]
    init, cond, incr = [p.strip() for p in header.split(";")]
    var = re.match(r"(\w+)\s*=", init).group(1)
    body_start = skip_ws(s, k + 1)
    body_end = statement_end(s, body_start)
    body = s[body_start:body_end]
    shadow = "decltype(%s) %s; " % (var, var) if private_shadow else ""
    rep = ("{ const fast_sint_t pomp_tid = pipr_omp::thread_num(), pomp_nth = pipr_omp::num_threads(); "
           "fast_sint_t pomp_it = 0; %s"
           "for (%s; %s; %s, ++pomp_it) { if (((pomp_it / (%s)) %% pomp_nth) != pomp_tid) { continue; } %s } }"
           % (shadow, init, cond, incr, chunk, body))
    return rep, body_end


pragma_re = re.compile(r"^[ \t]*#pragma omp ([^\n]*)\n", re.M)
counts = {}


def transform(src):
    out = []
    pos = 0
    while True:
        m = pragma_re.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        out.append(src[pos:m.start()])
        text = m.group(1).strip()
        kind = text.split()[0]
        key = kind + (" for" if text.split()[1:2] == ["for"] else "")
        counts[key] = counts.get(key, 0) + 1
        after = m.end()
        if kind == "parallel" and text.split()[1:2] == ["for"]:
            chunk = clause(text, "schedule").split(",")[1].strip()
            nth = nth_expr(text)
            b = skip_pp_and_ws(src, after)
            out.append(src[after:b])
            rep, end = rewrite_for(src, after, chunk)
            out.append("pipr_omp::parallel(%s, [&]() %s);\n" % (nth, transform(rep)))
            pos = end
        elif kind == "parallel":
            nth = nth_expr(text)
            b = skip_pp_and_ws(src, after)
            e = statement_end(src, b)
            body = src[b:e]
            if not body.startswith("{"):
                body = "{ " + body + " }"
            out.append(src[after:b])  # keep interleaved preprocessor lines
            out.append("pipr_omp::parallel(%s, [&]() %s);" % (nth, transform(body)))
            pos = e
        elif kind == "for":
            chunk = clause(text, "schedule").split(",")[1].strip()
            b = skip_pp_and_ws(src, after)
            out.append(src[after:b])
            rep, end = rewrite_for(src, after, chunk)
            out.append(transform(rep) + " pipr_omp::barrier();")
            pos = end
        elif kind == "barrier":
            out.append("pipr_omp::barrier();\n")
            pos = after
        elif kind == "master":
            out.append("if (pipr_omp::thread_num() == 0)\n")
            pos = after
        elif kind == "single":
            b = skip_pp_and_ws(src, after)
            e = statement_end(src, b)
            out.append(src[after:b])
            out.append("{ if (pipr_omp::thread_num() == 0) %s pipr_omp::barrier(); }" % transform(src[b:e]))
            pos = e
        elif kind.startswith("critical"):
            b = skip_pp_and_ws(src, after)
            assert src[b] == "{"
            out.append(src[after:b])
            out.append("{ pipr_omp::CriticalGuard pomp_critical_guard;")
            pos = b + 1
        else:
            raise RuntimeError("unhandled pragma: " + text)
    return "".join(out)


out = [transform(src)]
res = "".join(out)
res = res.replace("omp_get_thread_num()", "pipr_omp::thread_num()")
res = res.replace("omp_get_num_threads()", "pipr_omp::num_threads()")
res = res.replace("omp_get_max_threads()", "pipr_omp::max_threads()")
res = res.replace("omp_get_dynamic()", "0")
res = res.replace("#include <omp.h>", "")
res = res.replace('#include "libsais.h"', "")
res = res.replace('#include "platform/platform.h"', "")
res = res.replace("#define LIBSAIS_OPENMP", "")

# Hoist system includes out of the namespace.
res = re.sub(r"^[ \t]*#[ \t]*include[ \t]*<[^>]*>[ \t]*$", "", res, flags=re.M)
# Public entry points become inline (header-only).
res = re.sub(r"^(int32_t|int64_t|void \*|void) (libsais\w*\()", r"inline \1 \2", res, flags=re.M)

# Collect every macro the body defines so the header can undefine them at the end.
macros = sorted(set(re.findall(r"^[ \t]*#[ \t]*define[ \t]+(\w+)", res, flags=re.M)))

head = r'''// pipr_libsais.hpp -- GENERATED from libsais 2.12.2 by omp2thread.py; do not edit by hand.
//
// libsais: Copyright (c) 2021-2026 Ilya Grebnov <ilya.grebnov@gmail.com>, licensed under
// Apache-2.0 WITH LLVM-exception (see https://github.com/IlyaGrebnov/libsais).  The only change
// is mechanical: every OpenMP pragma is rewritten into calls on the zero-dependency std::thread
// runtime in pipr_omp.hpp, so the parallel suffix sorting and parallel inverse BWT paths are
// available without an OpenMP compiler or runtime.  Everything lives in namespace pipr_sais.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef PIPR_LIBSAIS_HPP_INCLUDED
#define PIPR_LIBSAIS_HPP_INCLUDED

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "pipr_omp.hpp"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wcast-align"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wshadow"
#endif

namespace pipr_sais {

@PROTOS@

static inline void * bsc_malloc(size_t size) { return std::malloc(size); }
static inline void bsc_free(void * address) { std::free(address); }
#ifndef UNUSED
#define UNUSED(_x) (void)(_x)
#endif

'''
tail = "\n}  // namespace pipr_sais\n\n" + "".join("#undef %s\n" % m for m in macros) + r'''
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#endif  // PIPR_LIBSAIS_HPP_INCLUDED
'''
sys.stderr.write("pragmas: %r\nmacros: %d\n" % (counts, len(macros)))
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(head + res + tail)
hdr = open(sys.argv[3], encoding="utf-8").read()
protos = []
for l in hdr.split("\n"):
    t = l.strip()
    if t.startswith("LIBSAIS_API ") and t.endswith(";"):
        protos.append("inline " + t[len("LIBSAIS_API "):])
head2 = head.replace("@PROTOS@", "\n".join(protos) + "\n")
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(head2 + res + tail)
