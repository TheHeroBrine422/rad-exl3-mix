# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""python -m rxrun.hostd HOSTCONF [--unit DIR] -- one host's side of the multi-host runner (w120, 11-12; rxrun.multi).

Daemon mode (what rxrun.multi starts on each host through ssh): line JSON on stdin / stdout.
  out  {"hello": NAME, "pid", "settings_stamp", "tree_stamp", "kinds", "slots", "limits", "levels_done": [..],
        "units": {ID: "running" | "finished"}}            once, at start
  in   {"id": ID, "kind": "level", "levels": [NAME, ..]}  build these ladder levels here (one rxrun.run, its devices)
       {"id": ID, "kind": "eval", "tag": T, "mix": {...}, "slices": [...]}   pack + mix + score here (below)
       {"ack": ID}                                       the coordinator has recorded ID's result (dir kept, marked)
       {"quit": true}
  out  {"id": ID, "event": "started"} / {"id": ID, "rc": 0 | 1, "result": {...}}   (results of units finished while no
        coordinator was connected are sent again after every hello until acked)
Every unit runs as its own detached process (`--unit DIR`, setsid): a dropped ssh (the box2 forward, a VM restart)
does not stop it; the next hostd sees DIR/result.json. A unit dir: ROOT/units/<ID>/{req.json, pid, unit.log,
result.json, acked}.

level unit: rxrun.run on the host's ladder conf (HOSTCONF "run_conf") restricted to the unit's levels, swj_batch = the
  unit's level count (one swj pass for all of them). Restartable as rxrun.run is. Result: per level DONE, jobs, wall.
eval unit (pack + score): {"tag", "mix": {"base": ALIAS | PATH, "levels": {weight: LEVEL, ...} | "trunk": LEVEL |
  "parity": {"even": LEVEL, "odd": LEVEL}, "donors": {weight: PATH, ...} (head / embedding / V2 donors), "act": MODE |
  {weight: MODE} (optional, w132 #172: radmix "act <weight> <mode>" lines, MODE f16 / a8t / a8g<N>; a string applies to
  every trunk weight; no "act" = the base's modes, f16 for the V2 base)}, "slices":
  [{"name": S, "parts": {"x": GOLDEN, "c": GOLDEN}}]}. Steps: every level's pack (HOSTCONF eval.pack_cmd on the level's
  final.recipe, conv.lock + ram.lock exclusive; packs kept in eval.packs and reused) -> the mix (eval.mix_cmd, radmix
  over the base container) -> each part scored (eval.score_cmd, the eval card's lock + ram.lock shared). Result: the
  search's results.jsonl fields (tag, bytes, bpw, positions, kld, p99, top1, slice) per slice pooled over its parts, the
  parts, and per-document KL sums (tools/eval/docstat/readout.py's inputs, small) -- rows files stay on the host.
Command templates: lists of strings with {recipe} {out} {reuse} {base} {mixfile} {mix} {golden} {card} {model} {progress}.
Census (w142, #178; HOSTCONF eval.census_cmd, optional): run on every mix before it is scored ({mix} {mixfile} {base}, e.g.
tools/store/census.py {mix} --mix {mixfile} --base {base} --fast [--expect-act a8g128 ...]); a non-zero exit fails the unit
unscored. A pass is remembered in <mix>.census (newer than the mix: not run again).
Virtual candidates (w162, #185; HOSTCONF eval.virtual = true): no mix file. The unit writes the manifest <tag>.mix (a
`base BASE` line, then the mixfile lines, which go to <tag>.mixfile), radiance reads it in place (rad-convert's packs are
the donors), and the scorer gets the manifest as its model. eval.virtual_bytes_cmd (e.g. [RAD_INFO, "--bytes", "{mix}"])
gives the served size; eval.census_virtual_cmd (optional; experiments/183-v3-search-restart/vload/census_manifest.py with
{mix} {mixfile} {base}) runs in place of census_cmd.
Hybrid candidates (w162 #185 B; w173 #185 hybrid: HOSTCONF eval.final_root = DIR, eval.final_codebook = mad by default,
eval.census_virtual_cmd REQUIRED): a level with DIR/LEVEL/READY (the rollout's marker) is served from its final/, so its trunk
lines are `<weight> final DIR/LEVEL/final codebook=CB` and no pack is built or read for it; every other level's trunk lines are
its pack, built as before. The manifest is served as a virtual one. The census is data/vload185/w173/census_hybrid.py: the
final lines against DIR/LEVEL/final.md5 (fail closed on any mismatch), the pack lines as census_manifest.py checks them.
Eval speed-ups (w123, #161; HOSTCONF eval): "cards": [{"card", "lock"}, ...] scores on the first free card (slots.eval
= cards + 1 lets the next unit's pack / mix run while the others score); "goldcat": true scores a slice's parts in one
radiance run (rxrun/goldcat.py: combined golden cached under "goldcat_dir", rows split back per part, byte-identical);
"ram_mode": "shared" (box2, ds8) makes pack and mix hold ram.lock shared after a RAM admission ("pack_ram_gib",
"mix_ram_gib"), so an eval never stops the host's level work; default "exclusive" (gpubox) as before (RamGate).
Early stop (w126, #166; TODO "Continuous early stop"): an eval line with "early_stop": {"rule", "ref": [[A_d, n_d], ..],
"parts": [..]} (the incumbent's per-document KL sums on the slice's one golden, in its order; rxrun/earlystop.py, a copy
of tools/search/v3/seqrule.py) is scored with HOSTCONF eval.score_cmd_progress (score_cmd + radiance --kld-progress
{progress}); the host follows the progress file, pairs each finished document with the incumbent's and kills the run
when the rule rejects. The slice's result then has "stopped": {k, z, d, ...}, its docs list holds the scored documents'
sums (null for the rest) and kld / positions cover the scored documents only. A run that is not stopped gives the same
result as without early stop (its rows file); the progress sums are checked against it.
Limits (HOSTCONF "limits"): kinds, k_min / k_max (levels outside are not taken), max_unit_est_h; the coordinator
checks them before it hands out a unit, hostd checks again."""
import argparse, fcntl, glob, hashlib, json, os, signal, subprocess, sys, threading, time

PARAMS = 26895998464
TREE_DIRS = ["tools/pipeline/rxq", "tools/pipeline/rxrun", "tools/pipeline/config", "tools/store", "tools/mix", "tools/e3/exl3frac", "tools/e3/exl3frac2", "tools/e3/exl3cb"]
SRC_EXT = (".py", ".cu", ".cuh", ".cpp", ".h", ".hip", ".toml")


def _hipify_output(name):
    """= rxq.engine._hipify_output (not imported: rxq.engine needs torch)"""
    return name.endswith(".hip") or "_hip." in name or name.startswith("hip_")


def tree_stamp(tree, dirs=None, exl3_src=None):
    """sha256 (16 hex) of the staged tree's sources (relative path + bytes) and the fork's kernel sources: two hosts
    with the same stamp run the same code (the rxq code stamp inside every tensor file proves it again later)"""
    h = hashlib.sha256(); files = []
    for d in dirs or TREE_DIRS:
        base = os.path.join(tree, d)
        for f in sorted(glob.glob(f"{base}/**/*", recursive=True)):
            if os.path.isfile(f) and f.endswith(SRC_EXT) and "__pycache__" not in f and not _hipify_output(os.path.basename(f)):
                files.append((os.path.relpath(f, tree), f))
    if exl3_src:
        for f in sorted(glob.glob(f"{exl3_src}/**/*", recursive=True)):
            if os.path.isfile(f) and f.endswith(SRC_EXT) and not _hipify_output(os.path.basename(f)):
                files.append(("exl3/" + os.path.relpath(f, exl3_src), f))
    for rel, f in files:
        h.update(rel.encode()); h.update(b"\0"); h.update(open(f, "rb").read()); h.update(b"\0")
    return h.hexdigest()[:16], len(files)


def load(p):
    if p.endswith(".toml"):
        import tomllib
        return tomllib.load(open(p, "rb"))
    return json.load(open(p))


class Host:
    def __init__(self, hc_path):
        self.hc_path = os.path.abspath(hc_path); self.hc = load(hc_path)
        self.name = self.hc["name"]; self.root = self.hc["root"]; self.U = f"{self.root}/units"
        os.makedirs(self.U, exist_ok=True)
        self.rc = load(self.hc["run_conf"]) if self.hc.get("run_conf") else None

    # ---------------------------------------------------------------------------------------------- identity
    def stamps(self):
        from rxq import config as C
        st = C.settings_stamp(C.load(self.rc["settings"])) if self.rc else None
        self.scales = C.scales_stamp(C.load(self.rc["settings"])) if self.rc else None
        env = (self.rc or {}).get("env") or {}
        ts, n = tree_stamp(self.hc["tree"], self.hc.get("tree_dirs"), env.get("RXQ_EXL3_SRC") or os.environ.get("RXQ_EXL3_SRC"))
        return st, ts, n

    def current(self, n):
        """level n is DONE at this host's settings and scales stamps (rxrun.run.level_current)"""
        from rxq import config as C, ladder
        from rxrun.run import level_current
        if not hasattr(self, "_cfg"):
            self._cfg = C.load(self.rc["settings"]); self._by = {v["name"]: v for v in ladder.levels(self._cfg)}
        lv = self._by.get(n)
        return lv is not None and level_current(f"{self.rc['root']}/{n}", self._cfg, lv, self.rc.get("steps"))

    def levels_done(self):
        if not self.rc: return []
        r = self.rc["root"]
        return sorted(n for n in (os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{r}/*/DONE")) if self.current(n))

    def units(self):
        out = {}
        for d in sorted(glob.glob(f"{self.U}/*/req.json")):
            u = os.path.dirname(d); i = os.path.basename(u)
            if os.path.exists(f"{u}/acked"): continue
            if os.path.exists(f"{u}/result.json"): out[i] = "finished"
            elif alive(u): out[i] = "running"
            else: out[i] = "dead"
        return out

    # ------------------------------------------------------------------------------------------------ daemon
    def serve(self):
        proto = os.fdopen(os.dup(1), "w", buffering=1); os.dup2(2, 1)
        wl = threading.Lock()

        def send(o):
            with wl: proto.write(json.dumps(o) + "\n"); proto.flush()
        st, ts, nf = self.stamps()
        send({"hello": self.name, "pid": os.getpid(), "settings_stamp": st, "scales_stamp": self.scales, "tree_stamp": ts, "tree_files": nf,
              "kinds": self.hc.get("limits", {}).get("kinds", ["level", "eval"]), "slots": self.hc.get("slots", {"level": 1, "eval": 1}),
              "limits": self.hc.get("limits", {}), "levels_done": self.levels_done(), "units": self.units()})
        stop = threading.Event(); sent = {}

        def watch():                                   # results of finished units (also ones started before this hostd)
            while not stop.is_set():
                for i, s in self.units().items():
                    if s == "running" or sent.get(i) == s: continue
                    if s == "finished":
                        try: r = json.load(open(f"{self.U}/{i}/result.json"))
                        except ValueError: continue
                        send({"id": i, "rc": r.get("rc", 1), "result": r})
                    else: send({"id": i, "rc": 1, "result": {"err": "unit process gone without a result (killed?)"}})
                    sent[i] = s
                stop.wait(2.0)
        th = threading.Thread(target=watch, daemon=True); th.start()
        for line in sys.stdin:
            if not line.strip(): continue
            req = json.loads(line)
            if req.get("quit"): break
            if "ack" in req:
                u = f"{self.U}/{req['ack']}"
                if os.path.isdir(u): open(f"{u}/acked", "w").close()
                continue
            try:
                self.start(req); send({"id": req["id"], "event": "started"})
            except Exception as e:                    # noqa: BLE001
                send({"id": req.get("id"), "rc": 1, "result": {"err": f"refused: {e}"}})
        stop.set()
        return 0

    def check_limits(self, req):
        lim = self.hc.get("limits", {})
        if req["kind"] not in lim.get("kinds", ["level", "eval"]): raise ValueError(f"kind {req['kind']} not taken here")
        if req["kind"] == "level":
            from rxq import config as C, ladder
            cfg = C.load(self.rc["settings"]); by = {v["name"]: v for v in ladder.levels(cfg)}
            for n in req["levels"]:
                if n not in by: raise ValueError(f"level {n} is not in this host's settings ladder (stamp differs?)")
                K = by[n]["K"]
                if K < lim.get("k_min", -1) or K > lim.get("k_max", 99): raise ValueError(f"level {n}: K{K} outside k_min / k_max")

    def start(self, req):
        i = req["id"]; u = f"{self.U}/{i}"
        if os.path.exists(f"{u}/req.json"):
            old = json.load(open(f"{u}/req.json"))
            if req.get("attempt", 0) > old.get("attempt", 0) and not alive(u):           # a retry: a fresh unit dir
                arch = f"{u}.a{old.get('attempt', 0)}-{int(time.time())}"; os.replace(u, arch); open(f"{arch}/acked", "w").close()
            elif alive(u) or os.path.exists(f"{u}/result.json"): return                # already here (a resent request)
        if not os.path.exists(f"{u}/req.json"): self.check_limits(req)
        os.makedirs(u, exist_ok=True)
        if not os.path.exists(f"{u}/req.json"):
            json.dump(req, open(f"{u}/req.json.part", "w")); os.replace(f"{u}/req.json.part", f"{u}/req.json")
        lf = open(f"{u}/unit.log", "a")
        p = subprocess.Popen([sys.executable, "-m", "rxrun.hostd", self.hc_path, "--unit", u], stdin=subprocess.DEVNULL,
                             stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ))
        lf.close(); open(f"{u}/pid", "w").write(str(p.pid))
        threading.Thread(target=p.wait, daemon=True).start()          # reap


def alive(u):
    try: pid = int(open(f"{u}/pid").read())
    except (OSError, ValueError): return False
    try: os.kill(pid, 0)
    except ProcessLookupError: return False
    except PermissionError: return True
    try:                                              # a zombie or a reused pid is not our unit
        return "rxrun.hostd" in open(f"/proc/{pid}/cmdline").read().replace("\0", " ") and \
            open(f"/proc/{pid}/stat").read().split(")")[-1].split()[0] != "Z"
    except OSError: return False


# --------------------------------------------------------------------------------------------------- units
class Lock:
    def __init__(self, path, excl):
        self.path, self.excl, self.fd = path, excl, None

    def __enter__(self):
        if self.path:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(self.fd, fcntl.LOCK_EX if self.excl else fcntl.LOCK_SH)
        return self

    def __exit__(self, *e):
        if self.fd is not None: fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd); self.fd = None


def mem_available_gib():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) / 2 ** 20
    return 0.0


class RamGate:
    """ram.lock for a pack / mix step, per host (HOSTCONF eval.ram_mode; w123, lead notes 11-12):
      "exclusive" (default; gpubox's memguard rule): ram.lock exclusive. On a host that also runs level work this
                  stops it: every card worker takes its card lock and then waits at ram.lock (shared) for the whole
                  pack, and so does the CPU lane's assemble / post (box2 + ds8, 11-12 15:14-15:51 CST)
      "shared":   ram.lock shared (beside level sessions and scores) after a RAM admission: wait until MemAvailable >=
                  eval.<step>_ram_gib (pack default 16: the k3 pack's anonymous peak is ~4 GiB, its file pages are
                  reclaimable; mix default 4: radmix's RSS is page cache). The pool's host-RAM guard still protects jobs.
    conv.lock (exclusive) keeps one pack / mix at a time per host."""
    DEFAULT_GIB = {"pack": 16.0, "mix": 4.0}

    def __init__(self, E, step, log=None):
        self.E, self.step, self.log = E, step, log
        self.shared = E.get("ram_mode", "exclusive") == "shared"
        self.lock = Lock(E.get("ram_lock"), not self.shared)

    def __enter__(self):
        if self.shared:
            need = float(self.E.get(f"{self.step}_ram_gib", self.DEFAULT_GIB.get(self.step, 8.0))); said = False
            while mem_available_gib() < need:
                if not said and self.log:
                    with open(self.log, "a") as f: f.write(f"# {self.step}: waiting for MemAvailable >= {need} GiB\n")
                said = True; time.sleep(5)
        self.lock.__enter__(); return self

    def __exit__(self, *e):
        self.lock.__exit__(*e)


class CardLock:
    """the eval card: HOSTCONF eval.cards = [{"card": N, "lock": PATH}, ...] -> the first whose lock is free (tried in
    order, polled every 2 s), held exclusive while the score runs; without eval.cards the single eval.card / card_lock
    (w123: several eval units of one host score on different cards; a unit's mix runs while the others score)"""
    def __init__(self, E):
        self.cards = E.get("cards") or [{"card": E.get("card", 0), "lock": E.get("card_lock")}]
        self.fd, self.card = None, None

    def __enter__(self):
        if len(self.cards) == 1 or not all(c.get("lock") for c in self.cards):
            c = self.cards[0]; self.card = c["card"]
            if c.get("lock"):
                self.fd = os.open(c["lock"], os.O_RDWR | os.O_CREAT, 0o644); fcntl.flock(self.fd, fcntl.LOCK_EX)
            return self
        while True:
            for c in self.cards:
                fd = os.open(c["lock"], os.O_RDWR | os.O_CREAT, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); self.fd, self.card = fd, c["card"]; return self
                except BlockingIOError:
                    os.close(fd)
            time.sleep(2)

    def __exit__(self, *e):
        if self.fd is not None: fcntl.flock(self.fd, fcntl.LOCK_UN); os.close(self.fd); self.fd = None


def sh(cmd, log, env=None, nice=10):
    with open(log, "a") as lf:
        lf.write(f"$ {' '.join(cmd)}\n"); lf.flush()
        return subprocess.run(["nice", "-n", str(nice)] + cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                              env=env or dict(os.environ)).returncode


def fill(tmpl, **kw):
    return [str(x).format(**kw) for x in tmpl]


def run_level(H, u, req):
    conf = dict(H.rc); conf["levels"] = list(req["levels"]); conf["swj_batch"] = max(1, len(req["levels"]))
    json.dump(conf, open(f"{u}/conf.json", "w"), indent=1)
    t = time.time()
    env = dict(os.environ); env.update({k: str(v) for k, v in (conf.get("env") or {}).items()})
    rc = sh([conf.get("python", sys.executable), "-m", "rxrun.run", f"{u}/conf.json"], f"{u}/rxrun.out", env=env, nice=0)
    res = {"rc": 0 if rc == 0 else 1, "kind": "level", "levels": {}, "wall": round(time.time() - t, 1), "host": H.name}
    for n in req["levels"]:
        d = f"{conf['root']}/{n}"; jl = f"{d}/logs/jobs.jsonl"
        recs = [json.loads(x) for x in open(jl)] if os.path.exists(jl) else []
        res["levels"][n] = {"done": H.current(n), "jobs": len(recs), "job_wall": round(sum(r.get("wall", 0) for r in recs), 1)}
    if not all(v["done"] for v in res["levels"].values()):
        res["rc"] = 1; res["err"] = f"rxrun.run rc {rc}, levels not DONE: {[n for n, v in res['levels'].items() if not v['done']]}"
    return res


def doc_sums(golden, rows):
    import numpy as np
    m = json.load(open(f"{golden}/kld.json")); gen = np.fromfile(f"{golden}/gen.u8", np.uint8).astype(bool)
    K = np.fromfile(rows, np.float32).reshape(-1, 4)
    out, allk = [], []
    for d in m["docs"]:
        s = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[s]
        k = K[s, 0][g].astype(np.float64); out.append([round(float(k.sum()), 6), int(g.sum())]); allk.append(k)
    return out, np.concatenate(allk) if allk else np.zeros(0)


def progress_docs(golden, prog, seen, gen=None):
    """new complete lines of a --kld-progress file -> {doc: [KL sum over the golden's gen positions, positions]}"""
    import numpy as np
    out = {}
    if not os.path.exists(prog): return out, seen
    with open(prog) as f:
        f.seek(seen)
        while True:
            l = f.readline()
            if not l or not l.endswith("\n"): break
            seen = f.tell(); j = json.loads(l)
            kl = np.fromfile(prog + ".kl", np.float32, count=j["rows"], offset=j["kl_off"]).astype(np.float64)
            g = gen[j["row0"]:j["row0"] + j["rows"]] if gen is not None else np.ones(j["rows"], bool)
            out[j["doc"]] = [round(float(kl[g].sum()), 6), int(g.sum())]
    return out, seen


def score_watch(E, mix, g, o, es, log, poll=0.5):
    """score golden g with --kld-progress and stop at the early-stop rule (w126). -> (rc, docs, stopped)"""
    import numpy as np
    from rxrun import earlystop as ES
    m = json.load(open(f"{g}/kld.json")); N = len(m["docs"]); gen = np.fromfile(f"{g}/gen.u8", np.uint8).astype(bool)
    ref, parts = es["ref"], es.get("parts") or ["all"] * N
    strata = es.get("strata")                                       # RULES-strata (#186): one stratum per document, or absent
    if len(ref) != N or len(parts) != N or (strata is not None and len(strata) != N):
        raise ValueError(f"early_stop ref / parts / strata for {N} documents: {len(ref)} / {len(parts)} / {len(strata or [])}")
    prog = o + ".progress"
    for f in (prog, prog + ".kl"):
        if os.path.exists(f): os.remove(f)
    P = ES.Paired(N, es["rule"]); docs = [None] * N; ptr = 0; seen = 0; stopped = None
    with CardLock(E) as cl, Lock(E.get("ram_lock"), False):
        cmd = fill(E["score_cmd_progress"], mix=mix, golden=g, out=o, card=cl.card, progress=prog)
        with open(log, "a") as lf:
            lf.write(f"$ {' '.join(cmd)}\n"); lf.flush()
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while True:
            done = p.poll() is not None
            new, seen = progress_docs(g, prog, seen, gen)
            for d, v in new.items(): docs[d] = v
            while ptr < N and docs[ptr] is not None and stopped is None:
                P.add(ref[ptr][0], docs[ptr][0], parts[ptr], strata[ptr] if strata else None); ptr += 1
                if P.check():
                    stopped = dict(P.summary(), at_s=round(time.time() - t0, 1))
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: p.wait(15)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL); p.wait()
                    with open(log, "a") as lf: lf.write(f"# early stop after {P.k} of {N} documents: z {P.z():+.3f}, log r {P.d():+.5f}\n")
            if stopped is not None or done: break
            time.sleep(poll)
    if stopped is not None:
        for f in glob.glob(o + ".json.part*"): os.remove(f)
        return 0, [docs[i] if i < ptr else None for i in range(N)], stopped
    return p.returncode, docs, None


def run_eval(H, u, req):
    E = H.hc["eval"]; R = H.rc["root"]; t0 = time.time()
    P = E.get("packs", f"{H.root}/packs"); MX = E.get("mixes", f"{H.root}/mixes"); SC = E.get("scores", f"{H.root}/scores")
    for d in (P, MX, SC): os.makedirs(d, exist_ok=True)
    mx = req["mix"]; tag = req["tag"]; log = f"{u}/eval.log"
    alias = E.get("aliases", {})
    rp = lambda x: alias.get(x, x)
    # the trunk assignment: weight -> level
    from rxq import mix as M
    trunk = M.trunk_names()
    if "levels" in mx: lv = dict(mx["levels"])
    elif "trunk" in mx: lv = {w: mx["trunk"] for w in trunk}
    else: lv = {w: mx["parity"]["even" if int(w.split(".")[1]) % 2 == 0 else "odd"] for w in trunk}
    need = sorted(set(lv.values()))
    # w162 (#185, B) and w173 (hybrid): with eval.final_root, a level whose final_root/LEVEL/READY marker exists is served from its
    # final/ (the rollout writes the marker only after the level's planes matched its pack); every other level from its pack, as before.
    fr = E.get("final_root")
    if fr and not E.get("census_virtual_cmd"): return {"rc": 1, "err": "eval.final_root needs eval.census_virtual_cmd (census_hybrid.py): not scored"}
    fin_lv = [n for n in need if fr and os.path.exists(f"{fr}/{n}/READY")]
    pk_lv = [n for n in need if n not in fin_lv]
    miss = [n for n in fin_lv if not os.path.exists(f"{fr}/{n}/final/model.safetensors.index.json")]
    if miss: return {"rc": 1, "err": f"final/ not on this host under {fr} (READY, so no pack): {miss}"}
    miss = [n for n in pk_lv if not H.current(n)]
    if miss: return {"rc": 1, "err": f"levels not built on this host: {miss}"}

    def pkn(n):                                                   # a pack per level and scales stamp (split, 11-12)
        s = json.load(open(f"{R}/{n}/DONE")).get("scales")
        return f"{P}/{n}" + (f"-s{s[:8]}" if s else "") + ".rad"
    for n in pk_lv:                                                              # packs (kept, reused by later evals)
        pk = pkn(n)
        if os.path.exists(pk): continue
        with Lock(E.get("conv_lock"), True), RamGate(E, "pack", log):
            if not os.path.exists(pk):
                if os.path.exists(pk + ".part"): os.remove(pk + ".part")
                rc = sh(fill(E["pack_cmd"], recipe=f"{R}/{n}/final.recipe", out=pk + ".part", reuse="", model=E.get("model", "")), log)
                if rc or not os.path.exists(pk + ".part"): return {"rc": 1, "err": f"pack {n} rc {rc} ({log})"}
                os.replace(pk + ".part", pk)
    virt = bool(E.get("virtual")) or bool(fr)                                 # w162 (#185): a manifest, not a mix file
    mf = f"{MX}/{tag}.mixfile" if virt else f"{MX}/{tag}.mix"
    mrad = f"{MX}/{tag}.mix" if virt else f"{MX}/{tag}.rad"
    cb = E.get("final_codebook", "mad")                           # w162 (#185, B): the codebook the levels' stamps record
    trunk_lines = [f"{w} final {fr}/{lv[w]}/final codebook={cb}" if lv[w] in fin_lv else f"{w} {pkn(lv[w])}" for w in trunk]
    lines = trunk_lines + [f"{w} {rp(p)}" for w, p in (mx.get("donors") or {}).items()]
    act = mx.get("act") or {}                                     # activation modes (w132): metadata only, same bytes
    if isinstance(act, str): act = {w: act for w in trunk}
    for w, m in act.items():
        if not (m in ("f16", "a8t") or (m.startswith("a8g") and m[3:].isdigit())): return {"rc": 1, "err": f"act {w} {m}: radmix sets f16 / a8t / a8g<N> only"}
    lines += [f"act {w} {m}" for w, m in act.items()]
    open(mf, "w").write("\n".join(lines) + "\n")
    if virt:
        if not E.get("virtual_bytes_cmd"): return {"rc": 1, "err": "virtual: HOSTCONF eval.virtual_bytes_cmd (rad-info --bytes) is needed"}
        open(mrad, "w").write(f"base {rp(mx['base'])}\n" + open(mf).read())
    elif not os.path.exists(mrad):
        with Lock(E.get("conv_lock"), True), RamGate(E, "mix", log):
            rc = sh(fill(E["mix_cmd"], out=mrad + ".part", base=rp(mx["base"]), mixfile=mf), log)
            if rc or not os.path.exists(mrad + ".part"): return {"rc": 1, "err": f"mix {tag} rc {rc} ({log})"}
            os.replace(mrad + ".part", mrad)
    cen = E.get("census_virtual_cmd") if virt else E.get("census_cmd")
    if cen:                                                       # w142 (#178, mining B2): the container must be what the mix
        ok = mrad + ".census"                                     # says before a KLD means anything (tools/store/census.py)
        if virt or not (os.path.exists(ok) and os.path.getmtime(ok) >= os.path.getmtime(mrad)):   # a manifest is rewritten each time
            rc = sh(fill(cen, mix=mrad, mixfile=mf, base=rp(mx["base"])), log)
            if rc: return {"rc": 1, "err": f"census {tag} rc {rc}: the container differs from its mix / expectations ({log}); not scored"}
            open(ok, "w").write("CENSUS PASS\n")
    import numpy as np
    if virt:                                                      # the served size, from radiance (rad-info --bytes)
        p = subprocess.run(fill(E["virtual_bytes_cmd"], mix=mrad), stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if p.returncode or not p.stdout.strip().isdigit():
            return {"rc": 1, "err": f"virtual bytes {tag}: rc {p.returncode} {p.stderr.strip()[-200:]}"}
        nbytes = int(p.stdout)
    else:
        nbytes = os.path.getsize(mrad)
    res = {"rc": 0, "kind": "eval", "tag": tag, "host": H.name, "bytes": nbytes,
                                          "bpw": nbytes * 8 / PARAMS, "slices": {}}
    def score(g, o):
        with CardLock(E) as cl, Lock(E.get("ram_lock"), False):
            return sh(fill(E["score_cmd"], mix=mrad, golden=g, out=o, card=cl.card), log, nice=0)
    es = req.get("early_stop") if E.get("score_cmd_progress") else None
    for sl in req["slices"]:
        parts = {}; ks = []
        if es and len(sl["parts"]) == 1:                          # early stop (w126): one golden, followed document by document
            (pn, g), = sl["parts"].items(); g = rp(g); o = f"{SC}/{tag}-{sl['name']}-{pn}"
            if not os.path.exists(o + ".json.rows"):
                rc, pdocs, stopped = score_watch(E, mrad, g, o, es, log)
                if stopped is not None:
                    kd = [d for d in pdocs if d is not None]; S = sum(d[0] for d in kd); n = sum(d[1] for d in kd)
                    parts[pn] = {"positions": n, "kld": S / n if n else None, "p99": None, "top1": None, "positions_all": None, "docs": pdocs}
                    res["slices"][sl["name"]] = {"tag": tag, "slice": sl["name"], "bytes": nbytes, "positions": n, "kld": S / n if n else 0.0,
                                                 "p99": None, "top1": None, "parts": parts, "stopped": stopped}
                    continue
                if rc or not os.path.exists(o + ".json.rows"): return {"rc": 1, "err": f"score {tag} {sl['name']}-{pn} rc {rc} ({log})"}
                full, _ = doc_sums(g, o + ".json.rows")
                if [d[0] for d in pdocs if d is not None] and any(d is not None and abs(d[0] - f[0]) > 1e-4 * max(1.0, abs(f[0])) for d, f in zip(pdocs, full)):
                    with open(log, "a") as lf: lf.write("# WARN progress sums differ from the rows file's\n")
        todo = [(pn, rp(g)) for pn, g in sl["parts"].items() if not os.path.exists(f"{SC}/{tag}-{sl['name']}-{pn}.json.rows")]
        if E.get("goldcat") and len(todo) > 1:                   # one run for every part (one load); rows split back per part
            from rxrun import goldcat
            cg = goldcat.cached(E.get("goldcat_dir", f"{H.root}/goldcat"), todo); o = f"{SC}/{tag}-{sl['name']}-cat"
            rc = score(cg, o)
            if rc or not os.path.exists(o + ".json.rows"): return {"rc": 1, "err": f"score {tag} {sl['name']} (goldcat) rc {rc} ({log})"}
            goldcat.report(cg, o + ".json.rows", f"{SC}/{tag}-{sl['name']}"); os.remove(o + ".json.rows")
        for pn, g in sl["parts"].items():
            g = rp(g); o = f"{SC}/{tag}-{sl['name']}-{pn}"
            if not os.path.exists(o + ".json.rows"):
                rc = score(g, o)
                if rc or not os.path.exists(o + ".json.rows"): return {"rc": 1, "err": f"score {tag} {sl['name']}-{pn} rc {rc} ({log})"}
            j = json.load(open(o + ".json"))["all"]; docs, k = doc_sums(g, o + ".json.rows")
            parts[pn] = {"positions": int(len(k)), "kld": float(k.mean()) if len(k) else None, "p99": float(np.percentile(k, 99)) if len(k) else None,
                         "top1": j.get("top1_agreement"), "positions_all": j.get("positions"), "docs": docs}
            ks.append(k)
        k = np.concatenate(ks); n_all = sum(p["positions_all"] or 0 for p in parts.values())
        top1 = sum((p["top1"] or 0) * (p["positions_all"] or 0) for p in parts.values()) / n_all if n_all else None
        res["slices"][sl["name"]] = {"tag": tag, "slice": sl["name"], "bytes": nbytes, "positions": int(len(k)), "kld": float(k.mean()),
                                     "p99": float(np.percentile(k, 99)), "top1": top1, "parts": parts}
    res["wall"] = round(time.time() - t0, 1)
    return res


def unit_main(hc, u):
    H = Host(hc); req = json.load(open(f"{u}/req.json"))
    try:
        res = run_level(H, u, req) if req["kind"] == "level" else run_eval(H, u, req) if req["kind"] == "eval" else {"rc": 1, "err": f"kind {req['kind']}"}
    except Exception as e:                            # noqa: BLE001
        import traceback; traceback.print_exc(); res = {"rc": 1, "err": repr(e)[:400]}
    res.setdefault("host", H.name); res["id"] = req["id"]; res["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(f"{u}/result.json.part", "w")); os.replace(f"{u}/result.json.part", f"{u}/result.json")
    return res["rc"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rxrun.hostd")
    ap.add_argument("hostconf"); ap.add_argument("--unit"); ap.add_argument("--stamp", action="store_true")
    a = ap.parse_args(argv)
    if a.unit: return unit_main(a.hostconf, a.unit)
    H = Host(a.hostconf)
    if a.stamp: print(json.dumps(dict(zip(("settings_stamp", "tree_stamp", "tree_files"), H.stamps())))); return 0
    signal.signal(signal.SIGHUP, signal.SIG_IGN)       # a dropped ssh ends stdin; the units go on anyway
    return H.serve()


if __name__ == "__main__":
    sys.exit(main())
