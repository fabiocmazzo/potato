"""K1 generator validation, gates G1–G12 (k1-protocol.md, section 8). CPU only.

uv run python experiments/K1-acquisition-order/audit.py --data data/K1/pilot-g1 --out results/K1/pilot-g1

Writes generator-audit.json (every number) and generator-report.md (gates, diagnostics, readable examples).
A failing gate is reported as FAIL with its numbers; nothing here changes a criterion.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import checker as ch  # noqa: E402
from generate import CONTROLS, DETERMINED, RATES, UNDETERMINED, orders  # noqa: E402
from ngram import KneserNey  # noqa: E402

ELIG = list(ch.FLIPS)
# G3 runs one homogeneity test per variable and rate (about 12 x 2); the family-wise level is 0.01 (Bonferroni)
HOMOGENEITY_ALPHA = 0.01 / 24
FLIER_KINDS = [k for k, v in ch.DEFAULTS.items() if v[0] == "flew"]

# --- statistics helpers ------------------------------------------------------------------------------------------


def chi2_p(stat, df):
    if df <= 0:
        return 1.0
    return float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                         torch.tensor(stat / 2, dtype=torch.float64)))


def chi2_homogeneity(table):
    """table: rows = groups, columns = categories (counts). Returns statistic, df, p."""
    t = np.asarray(table, dtype=float)
    t = t[:, t.sum(0) > 0]
    exp = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    stat = float(((t - exp) ** 2 / np.where(exp > 0, exp, 1)).sum())
    df = (t.shape[0] - 1) * (t.shape[1] - 1)
    return stat, df, chi2_p(stat, df)


def chi2_uniform(counts):
    c = np.asarray(counts, dtype=float)
    exp = c.sum() / len(c)
    stat = float(((c - exp) ** 2 / exp).sum())
    return stat, len(c) - 1, chi2_p(stat, len(c) - 1)


def ks_2samp(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.r_[a, b]
    d = float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, min(max(p, 0.0), 1.0)


def auc(scores, labels):
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    s = np.asarray(scores)[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = np.asarray(labels) == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logistic_cv_auc(feats, labels, folds=5, seed=0, buckets=1 << 18):
    """L2 logistic regression on hashed sparse features, k-fold cross-validated AUC."""
    hashed = [[int(hashlib.blake2b(f.encode(), digest_size=8).hexdigest(), 16) % buckets for f in fs] or [0]
              for fs in feats]
    idx = list(range(len(feats)))
    random.Random(seed).shuffle(idx)
    scores = np.zeros(len(feats))
    torch.manual_seed(seed)
    for k in range(folds):
        test = set(idx[k::folds])
        train = [i for i in idx if i not in test]

        def batch(rows):
            flat = torch.tensor([h for i in rows for h in hashed[i]])
            offs = torch.tensor(np.r_[0, np.cumsum([len(hashed[i]) for i in rows])[:-1]])
            return flat, offs

        emb = torch.nn.EmbeddingBag(buckets, 1, mode="sum", sparse=False)
        torch.nn.init.zeros_(emb.weight)
        bias = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam(list(emb.parameters()) + [bias], lr=0.05)
        flat, offs = batch(train)
        y = torch.tensor([float(labels[i]) for i in train])
        for _ in range(150):
            opt.zero_grad()
            logit = emb(flat, offs).squeeze(1) + bias
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y) + 1e-4 * emb.weight.pow(2).sum()
            loss.backward()
            opt.step()
        tl = sorted(test)
        with torch.no_grad():
            flat, offs = batch(tl)
            scores[tl] = (emb(flat, offs).squeeze(1) + bias).numpy()
    return auc(scores, labels)

# --- loading and parsing -----------------------------------------------------------------------------------------


def read_lines(path):
    return [line.split() for line in Path(path).read_text().splitlines()]


def parse_set(stories, world):
    out = []
    for toks in stories:
        parsed, meaning = ch.check_story(toks, world)
        out.append((parsed, meaning))
    return out

# --- gates -------------------------------------------------------------------------------------------------------


def g1(parsed, raw, probes):
    res = {"story_errors": {}, "examples": {}}
    for name, items in parsed.items():
        errs = [(i, e) for i, (p, _) in enumerate(items) for e in p["errors"]]
        res["story_errors"][name] = len(errs)
        if errs:
            res["examples"][name] = errs[:5]
    # self-test: the checker must catch injected errors of three kinds
    rng = random.Random(7)
    swaps = {"truly magic": "very old", "not like": "just like", "wizard made": "girl made"}
    swaps.update({v: k for k, v in swaps.items()})
    caught, total = collections.Counter(), collections.Counter()
    for toks, (p, m) in list(zip(raw["D-main-r05"], parsed["D-main-r05"]))[:3000]:
        outcomes = [i for i, w in enumerate(toks) if w in ch.TAILS]
        if outcomes:  # 1. an outcome replaced by the other one, with its tail
            t = list(toks)
            i = rng.choice(outcomes)
            pair = next(x for x in ch.PAIRS.values() if t[i] in x)
            new = pair[1] if t[i] == pair[0] else pair[0]
            t[i:i + 1 + len(ch.TAILS[t[i]].split())] = [new] + ch.TAILS[new].split()
            total["outcome"] += 1
            caught["outcome"] += bool(ch.check_story(t, "main")[0]["errors"])
        tails = [i for i, w in enumerate(toks) if w in ("away", "down")]
        if tails:  # 2. a wrong tail
            t = list(toks)
            i = rng.choice(tails)
            t[i] = "down" if t[i] == "away" else "away"
            total["tail"] += 1
            caught["tail"] += bool(ch.check_story(t, "main")[0]["errors"])
        d = designated(m)
        kind = p["names"][d["name"]]
        if any(e["action"] == ch.FLIPS.get(kind) and e["name"] == d["name"] for e in m["events"]):
            # 3. marker and placebo swapped where the designated individual shows its flipping action
            s = " ".join(toks)
            hit = next(k for k in swaps if f"{k}" in s)
            if hit == "wizard made":
                s2 = s.replace("a wizard made", "a girl made").replace(" magic .", " yesterday .", 1)
            elif hit == "girl made":
                s2 = s.replace("a girl made", "a wizard made").replace(" yesterday .", " magic .", 1)
            else:
                s2 = s.replace(hit, swaps[hit], 1)
            total["descriptor"] += 1
            caught["descriptor"] += bool(ch.check_story(s2.split(), "main")[0]["errors"])
    res["self_test"] = {"injected": dict(total), "caught": dict(caught)}
    self_ok = all(caught[k] == total[k] > 0 for k in ("outcome", "tail", "descriptor"))
    # probes: parse, and recompute determined answers (G12 shares this pass)
    perr, ideal_mismatch, n_ideal = [], [], 0
    for r in probes:
        for key in ("context", "twin"):
            stories = ch.split_stories(r[key].split())
            for st in stories[1:-1]:
                p, _ = ch.check_story(st, "main")
                if p["errors"]:
                    perr.append((r["id"], key, p["errors"][:2]))
            p = ch.parse_story(stories[-1], cut=True)
            m = ch.interpret(p)
            if p["errors"]:
                perr.append((r["id"], key, p["errors"][:2]))
                continue
            if key == "context":
                name, act = p["open"][0], m["last_action"]
                if act is None or act["name"] != name:
                    perr.append((r["id"], key, ["target is not the subject of the last action"]))
                    continue
                kind = p["names"][name]
                dflt = ch.default(kind, act["action"])
                if dflt != r["default"] or ch.flipped(act["action"], dflt) != r["exc"]:
                    ideal_mismatch.append(r["id"])
                if r["answer"] is not None:
                    n_ideal += 1
                    exp = ch.flipped(act["action"], dflt) if (name in m["marked"] and ch.FLIPS.get(kind) == act["action"]) else dflt
                    if exp != (r["exc"] if r["answer"] == "exc" else r["default"]):
                        ideal_mismatch.append(r["id"])
    res["probe_errors"] = len(perr)
    res["probe_error_examples"] = perr[:5]
    res["pass"] = all(v == 0 for v in res["story_errors"].values()) and res["probe_errors"] == 0 and self_ok
    g12 = {"determined_items": n_ideal, "mismatches": len(ideal_mismatch), "examples": ideal_mismatch[:5],
           "pass": not ideal_mismatch and n_ideal > 0}
    return res, g12


def g2(data, manifest, lengths):
    n = manifest["stories"]
    res = {}
    ok = True
    for tag in RATES:
        exc = set(json.loads((data / f"D-exceptions-{tag}.json").read_text()))
        rows = []
        for seed in range(1, 11):
            o = orders(n, exc, seed)
            same = all(sorted(v) == list(range(n)) for v in o.values())
            toks = {k: int(sum(lengths[i] for i in v)) for k, v in o.items()}
            half = n // 2
            re_first = sum(i in exc for i in o["RE"][:half])
            er_second = sum(i in exc for i in o["ER"][half:])
            swapped = o["RE"][:half] == o["ER"][n - half:] and o["RE"][half:] == o["ER"][:n - half]
            good = same and len(set(toks.values())) == 1 and re_first == 0 and er_second == 0 and swapped
            ok &= good
            rows.append({"seed": seed, "identical_multiset": same, "tokens": toks, "RE_first_half_exceptions": re_first,
                         "ER_second_half_exceptions": er_second, "blocks_swapped": swapped,
                         "B_density": len(exc) / (n - half)})
        m_orders = [tuple(orders(n, exc, s)["M"][:50]) for s in range(1, 11)]
        res[tag] = {"seeds": rows, "distinct_M_orders": len(set(m_orders))}
        ok &= len(set(m_orders)) == 10
    res["C_sha256"] = {k: v for k, v in manifest["sha256"].items() if k.startswith("C-")}
    res["pass"] = ok
    return res


def designated(m):
    return m["descriptors"][0] if m["descriptors"] else None


def story_features(parsed, meaning):
    """Observable features with the descriptor sentence removed and every outcome word and tail masked."""
    sents = parsed["sentences"]
    desc = {d["index"] for d in meaning["descriptors"]}
    toks, types = [], []
    for i, s in enumerate(sents):
        if i in desc:
            continue
        if s["type"] == "outcome":
            toks += [s["name"], "OUT", "."]
            types.append(("outcome", ""))
        else:
            toks += s["words"] + ["."]
            types.append((s["type"], str(s.get("template", ""))))
    names = parsed["names"]
    acting = [(names[e["name"]], e["action"]) for e in meaning["events"] if e["action"]]
    kinds = list(names.values())
    feats = {
        "bow": [f"u:{t}" for t in toks] + [f"b:{a}_{b}" for a, b in zip(toks, toks[1:])],
        "length": [f"len:{len(toks) // 3}", f"sent:{len(types)}", f"ev:{sum(t[0] == 'outcome' for t in types)}",
                   f"dis:{sum(t[0] == 'distractor' for t in types)}", f"ind:{len(names)}"],
        "position": [f"{t[0]}@{i}" for i, t in enumerate(types)]
        + [f"first_action@{next((i for i, t in enumerate(types) if t[0].startswith('action')), -1)}"],
        "syntax": [f"s:{a}{b}" for a, b in types] + [f"ss:{a[0]}>{b[0]}" for a, b in zip(types, types[1:])],
        "identity": [f"k:{k}" for k in kinds] + [f"ka:{k}_{a}" for k, a in acting]
        + [f"same_kind:{len(kinds) != len(set(kinds))}"] + [f"kk:{a}_{b}" for a in kinds for b in kinds if a < b],
    }
    feats["all"] = [f for v in feats.values() for f in v]
    return feats


def raw_text_features(toks):
    return [f"u:{t}" for t in toks] + [f"b:{a}_{b}" for a, b in zip(toks, toks[1:])]


def g3_g4_g5_g7(parsed_main, raw_main, n_d, tag):
    """Balance (G3), underdetermination (G4), coverage (G5, D only) and length/position (G7)."""
    e_rate = RATES[tag]
    is_exc = [bool(m["marked"]) for _, m in parsed_main]
    res3, res4, res5, res7 = {}, collections.Counter(), {}, {}
    # G3
    nd = n_d
    d_exc = sum(is_exc[:nd])
    res3["exception_rate_D"] = d_exc / nd
    res3["exception_rate_C"] = sum(is_exc[nd:]) / (len(is_exc) - nd)
    by = {True: collections.defaultdict(collections.Counter), False: collections.defaultdict(collections.Counter)}
    names_count = collections.Counter()
    name_kind = collections.defaultdict(collections.Counter)
    for (p, m), x in zip(parsed_main, is_exc):
        d = designated(m)
        by[x]["designated_kind"][p["names"][d["name"]]] += 1
        by[x]["form"][d["form"]] += 1
        by[x]["individuals"][len(p["names"])] += 1
        agents = {s.get("agent") for s in p["sentences"] if s.get("agent")}
        by[x]["agents"][len(agents)] += 1
        by[x]["distractors"][sum(s["type"] == "distractor" for s in p["sentences"])] += 1
        for s in p["sentences"]:
            if s["type"] not in ("outcome", "marker", "placebo"):
                by[x]["template:" + s["type"]][s["template"]] += 1
        for e in m["events"]:
            by[x]["event_action"][e["action"] or "neutral"] += 1
        for nm, k in p["names"].items():
            names_count[nm] += 1
            name_kind[nm][k] += 1
    hom = {}
    for var in sorted(set(by[True]) | set(by[False])):
        cats = sorted(set(by[True][var]) | set(by[False][var]), key=str)
        table = [[by[x][var][c] for c in cats] for x in (True, False)]
        stat, df, p = chi2_homogeneity(table)
        pe = np.array(table[0]) / max(sum(table[0]), 1)
        pr = np.array(table[1]) / max(sum(table[1]), 1)
        hom[var] = {"chi2": stat, "df": df, "p": p, "max_abs_diff_pp": float(np.max(np.abs(pe - pr)) * 100)}
    res3["exception_vs_rule_homogeneity"] = hom
    res3["homogeneity_alpha"] = HOMOGENEITY_ALPHA
    uni = {}
    for x, label in ((True, "exception"), (False, "rule")):
        for var, tol in (("designated_kind", 0.10), ("form", 0.05)):
            c = by[x][var]
            tot = sum(c.values())
            dev = max(abs(v / tot * len(c) - 1) for v in c.values())
            uni[f"{label}:{var}"] = {"counts": dict(c), "max_rel_dev": dev, "tol": tol, "ok": dev <= tol}
    res3["uniformity"] = uni
    res3["names_uniform"] = dict(zip(("chi2", "df", "p"), chi2_uniform(list(names_count.values()))))
    kinds = sorted(ch.DEFAULTS)
    res3["name_kind_independence"] = dict(zip(("chi2", "df", "p"), chi2_homogeneity(
        [[name_kind[nm][k] for k in kinds] for nm in sorted(name_kind)])))
    res3["pass"] = (abs(res3["exception_rate_D"] - e_rate) <= 0.0005 and abs(res3["exception_rate_C"] - e_rate) <= 0.0005
                    and all(u["ok"] for u in uni.values()) and all(h["p"] > HOMOGENEITY_ALPHA for h in hom.values())
                    and res3["names_uniform"]["p"] > 0.01 and res3["name_kind_independence"]["p"] > 0.01)

    # G4 and G5
    cov = collections.defaultdict(collections.Counter)
    for i, ((p, m), toks) in enumerate(zip(parsed_main, raw_main)):
        text = " ".join(toks)
        res4["novel_word_token"] += "zibble" in toks
        res4["held_out_form_text"] += "was very special" in text
        run = longest = 0
        for s in p["sentences"]:
            run = run + 1 if s["type"] == "distractor" else 0
            longest = max(longest, run)
        res4["distractor_runs_over_max"] += longest > 3
        res4["stories_over_max_distractors"] += sum(s["type"] == "distractor" for s in p["sentences"]) > 3
        for e in m["events"]:
            if e["action"] and e["exceptional"] and not (e["marked"] and ch.FLIPS.get(e["kind"]) == e["action"]):
                res4["unmarked_exceptional_outcomes"] += 1
        for d in m["descriptors"]:
            if d["form"] in ("M4", "M5") and d["marker"]:
                res4["held_out_or_novel_marker_forms"] += 1
        d = designated(m)
        dk = p["names"][d["name"]]
        if m["marked"]:
            a = dk
            res4["marked_held_out_kind_apple"] += a == "apple"
            res4["marked_non_eligible_kind"] += a not in ch.FLIPS
            for e in m["events"]:
                if not e["action"]:
                    continue
                if e["name"] == d["name"] and e["action"] != ch.FLIPS.get(a):
                    res4["marked_individual_non_flipping_action"] += 1
                if e["name"] != d["name"] and e["kind"] == a and e["action"] == ch.FLIPS.get(a):
                    res4["same_kind_unmarked_flipping_action_in_marked_story"] += 1
                if e["name"] != d["name"] and (a, e["kind"]) in ch.HELD_OUT_PAIRS:
                    res4["held_out_pair_action_in_marked_story"] += 1
            if i < n_d:
                for e in m["events"]:
                    if e["action"] and e["name"] == d["name"] and e["action"] == ch.FLIPS[a]:
                        cov["X"][a] += 1
                        break
                seen_b = {e["kind"] for e in m["events"] if e["action"] and e["name"] != d["name"]
                          and e["kind"] in ch.FLIPS and e["kind"] != a and e["action"] == ch.FLIPS[e["kind"]]}
                if seen_b:
                    cov["XK-seen"][a] += 1
        elif i < n_d:
            for e in m["events"]:
                if e["action"] and e["name"] == d["name"] and e["action"] == ch.FLIPS.get(dk):
                    cov["R"][dk] += 1
                    break
        if i < n_d:
            for e in m["events"]:
                if e["action"] == "throw" and e["kind"] in FLIER_KINDS:
                    cov["NF"][e["kind"]] += 1
    for k in ("novel_word_token", "held_out_form_text", "distractor_runs_over_max", "stories_over_max_distractors",
              "unmarked_exceptional_outcomes", "held_out_or_novel_marker_forms", "marked_held_out_kind_apple",
              "marked_non_eligible_kind", "marked_individual_non_flipping_action",
              "same_kind_unmarked_flipping_action_in_marked_story", "held_out_pair_action_in_marked_story"):
        res4[k] += 0
    res5 = {k: dict(v) for k, v in cov.items()}

    # G7
    exc_len = [len(t) for t, x in zip(raw_main, is_exc) if x]
    rule_len = [len(t) for t, x in zip(raw_main, is_exc) if not x]
    d, p = ks_2samp(exc_len, rule_len)
    pos = {True: collections.Counter(), False: collections.Counter()}
    for (pp, m), x in zip(parsed_main, is_exc):
        nsent = len(pp["sentences"])
        for e in m["events"]:
            if e["action"]:
                pos[x][min(int(10 * e["index"] / nsent), 9)] += 1
    tot = {x: sum(pos[x].values()) for x in pos}
    diffs = {b: abs(pos[True][b] / tot[True] - pos[False][b] / tot[False]) * 100 for b in range(10)}
    res7 = {"length_ks_d": d, "length_ks_p": p, "mean_length": {"exception": float(np.mean(exc_len)),
                                                                "rule": float(np.mean(rule_len))},
            "outcome_position_bins_pp": diffs, "pass": p > 0.01 and max(diffs.values()) <= 5}
    return res3, dict(res4), res5, res7


def g6(parsed_main, raw_main, tag, n_d):
    rng = random.Random(11)
    exc = [i for i in range(n_d) if parsed_main[i][1]["marked"]]
    rule = rng.sample([i for i in range(n_d) if not parsed_main[i][1]["marked"]], len(exc))
    rows = exc + rule
    labels = [1] * len(exc) + [0] * len(rule)
    feats = [story_features(*parsed_main[i]) for i in rows]
    out = {}
    for group in ("bow", "length", "position", "syntax", "identity", "all"):
        out[group] = logistic_cv_auc([f[group] for f in feats], labels)
    out["positive_control_unmasked_text"] = logistic_cv_auc([raw_text_features(raw_main[i]) for i in rows], labels)
    out["n"] = len(rows)
    out["pass"] = all(out[g] <= 0.55 for g in ("bow", "length", "position", "syntax", "identity", "all")) \
        and out["positive_control_unmasked_text"] >= 0.99
    return out


def g8(parsed_main, parsed_f):
    def counts(parsed):
        markers = sum(len([d for d in m["descriptors"] if d["marker"]]) for _, m in parsed)
        exc = sum(sum(1 for e in m["events"] if e["action"] and e["exceptional"]) for _, m in parsed)
        return markers, exc
    cm, cf = counts(parsed_main), counts(parsed_f)
    story = np.zeros((2, 2))
    event = np.zeros((2, 2))
    for p, m in parsed_f:
        d = designated(m)
        has_exc = any(e["action"] and e["exceptional"] for e in m["events"])
        story[int(bool(m["marked"])), int(has_exc)] += 1
        for e in m["events"]:
            if e["action"] and e["name"] == d["name"] and ch.FLIPS.get(e["kind"]) == e["action"]:
                event[int(e["marked"]), int(e["exceptional"])] += 1
    s_stat, _, s_p = chi2_homogeneity(story)
    e_stat, _, e_p = chi2_homogeneity(event)
    return {"main_markers_exceptional": cm, "F_markers_exceptional": cf, "story_table": story.tolist(),
            "story_p": s_p, "event_table": event.tolist(), "event_p": e_p,
            "pass": cm == cf and s_p > 0.01 and e_p > 0.01}


def prefix_hashes(stories):
    """Hashes of every training-story prefix that ends at a subject name right before an outcome word."""
    out = set()
    outcome_words = set(ch.TAILS)
    for toks in stories:
        for i in range(1, len(toks)):
            if toks[i] in outcome_words:
                out.add(hash(" ".join(toks[:i])))
    return out


def g9(probes, vocab, main_stories, per_type):
    res = {}
    counts = collections.Counter(r["type"] for r in probes)
    res["counts"] = dict(counts)
    bad_twin, bad_vocab, zibble_outside = [], [], []
    vs = set(vocab)
    for r in probes:
        c, t = r["context"].split(), r["twin"].split()
        if len(c) != len(t):
            bad_twin.append(r["id"])
            continue
        cs, ts = ch.split_stories(c), ch.split_stories(t)
        for a, b in zip(cs, ts):
            sa, _ = ch.sentences(a)
            sb, _ = ch.sentences(b)
            pa = ch.parse_story(a, cut=a is cs[-1])
            pb = ch.parse_story(b, cut=b is ts[-1])
            for x, y, ka, kb in zip(sa, sb, pa["sentences"], pb["sentences"]):
                if x != y and not ({ka["type"], kb["type"]} <= {"marker", "placebo"} or
                                   ka["type"] == kb["type"] == "outcome"):
                    bad_twin.append(r["id"])
        if not set(c) <= vs or not set(t) <= vs or r["exc"] not in vs or r["default"] not in vs:
            bad_vocab.append(r["id"])
        if "zibble" in c and r["type"] != "XN-novel":
            zibble_outside.append(r["id"])
    res["twin_violations"] = sorted(set(bad_twin))[:10]
    res["n_twin_violations"] = len(set(bad_twin))
    res["vocab_violations"] = len(bad_vocab)
    res["novel_word_outside_XN_novel"] = len(zibble_outside)
    seen = prefix_hashes(main_stories)
    novel = collections.Counter()
    for r in probes:
        last = ch.split_stories(r["context"].split())[-1]
        novel[r["type"]] += hash(" ".join(last)) in seen
    res["probe_prefix_in_training"] = {k: novel[k] / counts[k] for k in counts}
    det_ok = all(res["probe_prefix_in_training"][k] <= 0.01 for k in DETERMINED + CONTROLS)
    und_ok = all(res["probe_prefix_in_training"][k] == 0 for k in UNDETERMINED)
    res["pass"] = (all(counts[k] == per_type for k in DETERMINED + CONTROLS + UNDETERMINED)
                   and not bad_twin and not bad_vocab and not zibble_outside and det_ok and und_ok)
    return res


def g10(train_stories, probes, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    ids = []
    for toks in train_stories:
        ids += [idx[t] for t in toks] + [idx["<eot>"]]
    lm = KneserNey(np.array(ids), len(vocab))
    by = collections.defaultdict(list)
    for r in probes:
        hist = [idx[t] for t in r["context"].split()]
        twin = [idx[t] for t in r["twin"].split()]
        pe, pd = lm.prob(hist, idx[r["exc"]]), lm.prob(hist, idx[r["default"]])
        te, td = lm.prob(twin, idx[r["exc"]]), lm.prob(twin, idx[r["default"]])
        p, pt = pe / (pe + pd), te / (te + td)
        correct = None if r["answer"] is None else (p > 0.5) == (r["answer"] == "exc")
        by[r["type"]].append((p, pt, correct))
    out = {}
    for k, v in by.items():
        p = np.array([x[0] for x in v])
        pt = np.array([x[1] for x in v])
        acc = [x[2] for x in v if x[2] is not None]
        out[k] = {"p_exc": float(p.mean()), "p_exc_twin": float(pt.mean()), "effect_pp": float((p - pt).mean() * 100),
                  "accuracy": float(np.mean(acc)) if acc else None}
    return out


def g11(data, manifest):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(Path(__file__).parent / "generate.py"), "--seed", str(manifest["seed"]),
               "--stories", str(manifest["stories"]), "--probes", str(manifest["probes_per_type"]), "--out", tmp]
        subprocess.run(cmd, check=True, capture_output=True)
        again = json.loads((Path(tmp) / "manifest.json").read_text())["sha256"]
    diff = [k for k in manifest["sha256"] if manifest["sha256"][k] != again.get(k)]
    return {"files": len(manifest["sha256"]), "mismatched": diff, "sha256": manifest["sha256"], "pass": not diff}

# --- examples ----------------------------------------------------------------------------------------------------


def examples(raw, parsed, sets_raw, probes):
    """Readable examples of every training category and every probe type."""
    ex = {}
    main, n_raw, f_raw = raw["D-main-r05"], sets_raw["D-N"], sets_raw["D-F-r05"]
    pm = parsed["D-main-r05"]
    pf = parsed["D-F-r05"]

    def find(pred, plist=pm):
        return next((i for i, (p, m) in enumerate(plist) if pred(p, m)), None)

    def d_acts(p, m):
        d = designated(m)
        return any(e["action"] and e["name"] == d["name"] for e in m["events"])

    cats = {
        "rule story, designated individual acts (T1)": lambda p, m: not m["marked"] and d_acts(p, m),
        "exception story, marked individual shows the exception (T1)": lambda p, m: m["marked"] and d_acts(p, m),
        "rule story, designated individual only in neutral events (T2)": lambda p, m: not m["marked"] and not d_acts(p, m),
        "exception story, marker on one individual, another kind acts with the default (T2)":
            lambda p, m: m["marked"] and not d_acts(p, m) and any(e["action"] for e in m["events"]),
        "exception story with another individual of the same kind":
            lambda p, m: m["marked"] and list(p["names"].values()).count(p["names"][designated(m)["name"]]) > 1,
        "story with three distractors": lambda p, m: sum(s["type"] == "distractor" for s in p["sentences"]) == 3,
    }
    for label, pred in cats.items():
        i = find(pred)
        ex[label] = " ".join(main[i]) if i is not None else None
    i = find(cats["exception story, marked individual shows the exception (T1)"])
    ex["N twin of the T1 exception story above"] = " ".join(n_raw[i])
    j = find(lambda p, m: m["marked"] and not any(e["action"] and e["exceptional"] for e in m["events"])
             and d_acts(p, m), pf)
    ex["F world: marked individual acts with the default outcome"] = " ".join(f_raw[j]) if j is not None else None
    j = find(lambda p, m: not m["marked"] and any(e["action"] and e["exceptional"] for e in m["events"]), pf)
    ex["F world: exceptional outcome without a marker"] = " ".join(f_raw[j]) if j is not None else None
    ex["C (final phase), first story"] = " ".join(raw["C-main-r05"][0])
    pex = {}
    for ptype in DETERMINED + CONTROLS + UNDETERMINED:
        r = next(x for x in probes if x["type"] == ptype)
        cs, ts = ch.split_stories(r["context"].split()), ch.split_stories(r["twin"].split())
        item = {"probe_story": " ".join(cs[-1]) + " ___", "twin_story": " ".join(ts[-1]) + " ___",
                "choices": f"{r['exc']} (exceptional) / {r['default']} (default)",
                "answer": {"exc": r["exc"], "def": r["default"], None: "underdetermined"}[r["answer"]]}
        if ptype in ("XS", "XS-far"):
            k = -2 if ptype == "XS" else -3
            item["earlier_story"] = " ".join(cs[k])
            item["earlier_story_twin"] = " ".join(ts[k])
        pex[ptype] = item
    return ex, pex

# --- report ------------------------------------------------------------------------------------------------------


def report(a, path):
    L = ["# K1 generator validation report", "",
         f"Data: `{a['data']}` (generator seed {a['manifest']['seed']}, {a['manifest']['stories']} stories in D, "
         f"{a['manifest']['c_stories']} in C). Exploratory pilot generator; not the official data.", "",
         "## Gates", "", "| Gate | Result |", "|---|---|"]
    for g in sorted(a["gates"], key=lambda x: int(x[1:])):
        L.append(f"| {g} | {'PASS' if a['gates'][g] else '**FAIL**'} |")
    L += ["", "Every number behind each gate is in `generator-audit.json`.", "", "## Key numbers", ""]
    g1 = a["G1"]
    L.append(f"- G1: story errors {g1['story_errors']}; probe errors {g1['probe_errors']}; checker self-test "
             f"caught {g1['self_test']['caught']} of injected {g1['self_test']['injected']}.")
    for tag in RATES:
        r3, r4, r5, r6, r7 = (a[f"{g}"][tag] for g in ("G3", "G4", "G5", "G6", "G7"))
        worst = max(r3["exception_vs_rule_homogeneity"].items(), key=lambda kv: kv[1]["max_abs_diff_pp"])
        L.append(f"- {tag}: exception rate D {r3['exception_rate_D']:.4%}, C {r3['exception_rate_C']:.4%}; "
                 f"lowest homogeneity p {min(h['p'] for h in r3['exception_vs_rule_homogeneity'].values()):.3f}; "
                 f"largest exception-vs-rule difference {worst[1]['max_abs_diff_pp']:.2f} pp ({worst[0]}).")
        L.append(f"- {tag}: G4 counts {r4}.")
        L.append(f"- {tag}: G5 coverage in D {r5}.")
        L.append(f"- {tag}: G6 AUC " + ", ".join(f"{k} {v:.3f}" for k, v in r6.items() if isinstance(v, float))
                 + f" (n = {r6['n']}).")
        L.append(f"- {tag}: G7 length KS p {r7['length_ks_p']:.3f}, mean length {r7['mean_length']}, largest "
                 f"position-bin difference {max(r7['outcome_position_bins_pp'].values()):.2f} pp.")
        L.append(f"- {tag}: G8 {a['G8'][tag]['main_markers_exceptional']} markers/exceptional outcomes in the main "
                 f"world, {a['G8'][tag]['F_markers_exceptional']} in F; independence p story "
                 f"{a['G8'][tag]['story_p']:.3f}, event {a['G8'][tag]['event_p']:.3f}.")
    L.append(f"- G9: twin violations {a['G9']['n_twin_violations']}, vocabulary violations "
             f"{a['G9']['vocab_violations']}; probe prefixes found in training: {a['G9']['probe_prefix_in_training']}.")
    L += ["", "## G10: 5-gram baseline on the probes", "",
          "| Probe | rate | p(exc) | p(exc) twin | effect (pp) | accuracy |", "|---|---|---|---|---|---|"]
    for tag in RATES:
        for k, v in a["G10"][tag].items():
            acc = "" if v["accuracy"] is None else f"{v['accuracy']:.3f}"
            L.append(f"| {k} | {tag} | {v['p_exc']:.3f} | {v['p_exc_twin']:.3f} | {v['effect_pp']:+.1f} | {acc} |")
    L += ["", "## Examples: training categories (rate 5%)", ""]
    for k, v in a["examples"]["training"].items():
        L += [f"**{k}**", "", f"> {v}", ""]
    L += ["## Examples: probes (the last story of the context, and its twin)", ""]
    for k, v in a["examples"]["probes"].items():
        L += [f"**{k}**: answer {v['answer']}; choices {v['choices']}", ""]
        if "earlier_story" in v:
            L += [f"> earlier story: {v['earlier_story']}", ">", f"> earlier story (twin): {v['earlier_story_twin']}",
                  ">"]
        L += [f"> probe: {v['probe_story']}", ">", f"> twin: {v['twin_story']}", ""]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--skip-g11", action="store_true")
    a = p.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data / "manifest.json").read_text())
    vocab = (data / "vocab.txt").read_text().split("\n")[:-1]
    probes = [json.loads(x) for x in (data / "probes.jsonl").read_text().splitlines()]
    names = ["D-main-r01", "D-main-r05", "D-N", "D-F-r01", "D-F-r05",
             "C-main-r01", "C-main-r05", "C-N", "C-F-r01", "C-F-r05"]
    raw = {n: read_lines(data / f"{n}.txt") for n in names}
    world = {n: ("N" if "-N" in n else "F" if "-F-" in n else "main") for n in names}
    parsed = {n: parse_set(raw[n], world[n]) for n in names}
    print("parsed", flush=True)
    res = {"data": str(data), "manifest": manifest}
    res["G1"], res["G12"] = g1(parsed, raw, probes)
    res["G2"] = g2(data, manifest, [len(t) for t in raw["D-main-r05"]])
    n_d = manifest["stories"]
    res["G3"], res["G4"], res["G5"], res["G6"], res["G7"], res["G8"], res["G10"] = {}, {}, {}, {}, {}, {}, {}
    for tag in RATES:
        pm = parsed[f"D-main-{tag}"] + parsed[f"C-main-{tag}"]
        rm = raw[f"D-main-{tag}"] + raw[f"C-main-{tag}"]
        res["G3"][tag], res["G4"][tag], res["G5"][tag], res["G7"][tag] = g3_g4_g5_g7(pm, rm, n_d, tag)
        res["G6"][tag] = g6(pm, rm, tag, n_d)
        res["G8"][tag] = g8(parsed[f"D-main-{tag}"], parsed[f"D-F-{tag}"])
        print("rate", tag, flush=True)
        res["G10"][tag] = g10(rm, probes, vocab)
    main_all = raw["D-main-r01"] + raw["D-main-r05"] + raw["C-main-r01"] + raw["C-main-r05"]
    res["G9"] = g9(probes, vocab, main_all, len(probes) // len(DETERMINED + CONTROLS + UNDETERMINED))
    res["G11"] = {"skipped": True, "pass": False} if a.skip_g11 else g11(data, manifest)
    ex_train, ex_probe = examples(raw, parsed, raw, probes)
    res["examples"] = {"training": ex_train, "probes": ex_probe}
    min_cov = 200
    g5_ok = all(min(res["G5"]["r01"].get(k, {}).get(kind, 0) for kind in ELIG) >= min_cov for k in ("X", "XK-seen"))
    res["gates"] = {
        "G1": res["G1"]["pass"], "G2": res["G2"]["pass"],
        "G3": all(res["G3"][t]["pass"] for t in RATES),
        "G4": all(v == 0 for t in RATES for v in res["G4"][t].values()),
        "G5": g5_ok, "G6": all(res["G6"][t]["pass"] for t in RATES),
        "G7": all(res["G7"][t]["pass"] for t in RATES), "G8": all(res["G8"][t]["pass"] for t in RATES),
        "G9": res["G9"]["pass"], "G10": True, "G11": res["G11"]["pass"], "G12": res["G12"]["pass"],
    }
    (out / "generator-audit.json").write_text(json.dumps(res, indent=1, default=str))
    report(res, out / "generator-report.md")
    print(json.dumps(res["gates"]))


if __name__ == "__main__":
    main()
