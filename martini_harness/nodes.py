"""The nodes of the per-molecule graph.

Deterministic nodes call martini_harness.core functions through `runner.call` and read the JSON records they write.
Agent nodes are LangChain agents (`create_agent`) that see only their own tools and the SKILL.md sections of
their stage. Gate nodes read the records to decide whether a step is complete; routing functions are in
graph.py.
"""
from __future__ import annotations

import json
import operator
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelFallbackMiddleware, ModelRetryMiddleware
from langchain_core.messages import HumanMessage, SystemMessage, messages_to_dict

from .config import HarnessConfig
from .core import cgbuild, multi_seed_check, sasa_check
from .runner import call, configure
from .system_prompts import system_prompt
from .tools import (ToolContext, make_design_tools, make_reference_tools, make_run_file_tool, more_output_tool,
                    run_design)
from .trace import JsonlTracer


class MolState(TypedDict, total=False):
    mol_id: str
    name: str
    smiles: str
    aa_topology: str
    moldir: str
    mode: str                     # "llm" or "replay"
    replay_log: str
    init_output: str
    evidence: str                 # the research step's evidence blocks (design research)
    mapping_summary: str          # mapping agent's final answer
    typing_summary: str
    feedback: str                 # gate message for the agent that is sent back
    attempts: dict
    repairs: int
    failure: str                  # what the last failed check reported
    stage_failed: str             # "build" or "test"
    status: str
    final_message: str
    events: Annotated[list[str], operator.add]


def _rjson(p: Path) -> Any:
    return json.loads(p.read_text()) if p.exists() else None


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"\n[... {len(s) - n} more characters]"


AGENT_TOOLS = {
    # node: (design.py commands, reference tools?, run-file tool?)
    # mapping and repair choose among the pipeline's partitions (P1-P3) and record no partition of their own;
    # mapping_open is the mapping node's profile when the pipeline supplied none: it records its own candidates
    "mapping": (["atoms", "hits", "open", "annotate", "match", "propose", "choose", "hydrogens", "vsite", "note", "show"],
                True, False),
    "mapping_open": (["atoms", "hits", "open", "annotate", "match", "propose", "candidate", "choose", "hydrogens", "vsite",
                      "note", "show"], True, False),
    "typing": (["atoms", "open", "annotate", "match", "evidence", "bead", "vsite", "note", "show", "check"], True, False),
    "repair": (["atoms", "open", "annotate", "match", "evidence", "propose", "choose", "bead", "vsite", "hydrogens", "note", "show",
                "check"], True, True),
}


def record_extra_checks(moldir: Path) -> None:
    """Copy the results of the checks that run after `cgbuild finalize` (multi-seed EM/eq1/eq2, SASA against the
    atomistic ensemble) into validation.json and report.md, so they outlive their working folders."""
    md = Path(moldir)
    val = _rjson(md / "validation.json")
    if not isinstance(val, dict):
        return
    lines = []
    seeds = _rjson(md / "multi_seed/results.json")
    if isinstance(seeds, dict) and seeds:
        runs = [r for v in seeds.values() for r in v]
        val["multi_seed"] = {"stages": "em, eq1, eq2", "seeds": runs, "all_ok": all(r.get("result") == "ok" for r in runs)}
        lines.append("- Multi-seed EM, eq1 and eq2: " + "; ".join(
            f"seed {r['seed']} {r['result']} ({r.get('lincs_warnings', 0)} LINCS warnings)" for r in runs))
    sasa = _rjson(md / "sasa/summary.json")
    mols = (sasa or {}).get("molecules") or []
    if mols:
        m = mols[0]
        val["sasa_check"] = {k: m.get(k) for k in ("aa_nm2", "aa_sd", "mapped_nm2", "mapped_sd", "difference_pct",
                                                   "difference_sd_pct", "band", "flags", "n_frames", "error")
                             if k in m}
        if "error" in m:
            lines.append(f"- SASA against the atomistic ensemble: failed ({m['error']})")
        else:
            lines.append(f"- SASA against the atomistic ensemble: mapped {m.get('mapped_nm2')} nm2, atomistic "
                         f"{m.get('aa_nm2')} nm2, difference {m.get('difference_pct')} % ({m.get('band')})")
    if not lines:
        return
    (md / "validation.json").write_text(json.dumps(val, indent=1) + "\n")
    rep = md / "report.md"
    if rep.exists():
        rep.write_text(rep.read_text().rstrip("\n") + "\n\n## Checks after finalize\n\n" + "\n".join(lines) + "\n")


def prune_outputs(moldir: Path, success: bool) -> str:
    """Remove working files once finalize has read them (record_extra_checks first); returns an event line.

    After a run that reaches execution_checked: the working folders test/, sasa/, multi_seed/, research/ (the
    atomistic ensemble cache), test_attempts/ and bonded/*.npz (ensemble frames). harness/ goes later, in the CLI, after
    the report node and the usage summary. A run that ends otherwise keeps them for diagnosis, except the SASA
    check's GROMACS working folders (sasa/summary.json stays) and the folders of multi-seed runs that passed
    (results.json and any failed seed's folder stay)."""
    md = Path(moldir)
    gone: list[str] = []

    def rm(p: Path) -> None:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        else:
            return
        gone.append(str(p.relative_to(md)))

    if success:
        for d in ("test", "sasa", "multi_seed", "research", "test_attempts"):
            rm(md / d)
        for p in (md / "bonded").glob("*.npz"):       # bonded/opls-ff-gen/ (a generated AA topology) stays
            rm(p)
        if (md / "bonded").is_dir() and not any((md / "bonded").iterdir()):
            (md / "bonded").rmdir()
        return f"cleanup: removed {len(gone)} working folders"
    for p in (md / "sasa").glob("*"):
        if p.is_dir():
            rm(p)
    seeds = _rjson(md / "multi_seed/results.json") or {}
    for runs in seeds.values() if isinstance(seeds, dict) else []:
        for r in runs:
            if r.get("result") == "ok":
                for d in (md / "multi_seed").glob(f"*/*/seed{r['seed']}"):
                    rm(d)
    for d in sorted((md / "multi_seed").glob("*/*"), reverse=True):     # empty <label>/<id> folders left behind
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            if not any(d.parent.iterdir()):
                d.parent.rmdir()
    return f"cleanup: removed {len(gone)} working files and folders (run not execution_checked: intermediates kept)"


class Pipeline:
    def __init__(self, cfg: HarnessConfig, moldir: Path, mode: str = "llm"):
        self.cfg = cfg
        self.moldir = moldir
        self.mode = mode
        self.ctx = ToolContext(cfg, moldir, max_chars=int(cfg.raw.get("tool_output_chars", 6000)))
        self.trace_path = moldir / "harness" / "trace.jsonl"
        self.max_repairs = int(cfg.env.get("max_repair_cycles", 3))
        configure(cfg)
        self._n = 0

    # ------------------------------------------------------------ helpers
    def _event(self, text: str) -> dict:
        return {"events": [text]}

    def _transcript(self, node: str, messages) -> None:
        self._n += 1
        p = self.moldir / "harness" / "transcripts" / f"{self._n:02d}_{node}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(messages_to_dict(messages), indent=1, default=str))

    def tools_for(self, node: str):
        cmds, refs, runfile = AGENT_TOOLS[node]
        tools = make_design_tools(self.ctx, cmds) + [more_output_tool(self.ctx)]
        if refs:
            tools += make_reference_tools(self.ctx)
        if runfile:
            tools.append(make_run_file_tool(self.ctx))
        return tools

    def run_agent(self, node: str, task: str, limit_key: str, profile: str | None = None) -> str:
        """One agent run of a graph node. `profile` (default: the node) picks the tools and the system prompt; the
        model, limits and trace stay those of the node."""
        from .models import node_models
        profile = profile or node
        primary, fallbacks = node_models(self.cfg, node)
        middleware = [ModelCallLimitMiddleware(run_limit=self.cfg.limit(limit_key), exit_behavior="end"),
                      ModelRetryMiddleware(max_retries=int(self.cfg.raw.get("model_retries", 4)), initial_delay=5.0, max_delay=90.0)]
        if fallbacks:
            middleware.append(ModelFallbackMiddleware(*fallbacks))
        agent = create_agent(model=primary, tools=self.tools_for(profile), system_prompt=system_prompt(self.cfg.prompts, profile),
                             middleware=middleware, name=f"{node}_agent")
        tracer = JsonlTracer(self.trace_path, node)
        try:
            out = agent.invoke({"messages": [HumanMessage(task)]},
                               config={"callbacks": [tracer], "tags": [node], "recursion_limit": 4 * self.cfg.limit(limit_key) + 20})
        except Exception as e:  # recorded, the gate decides what happens next
            tracer._write({"event": "agent_error", "error": f"{type(e).__name__}: {e}"[:3000]})
            return f"[agent error] {type(e).__name__}: {e}"
        msgs = out["messages"]
        self._transcript(node, msgs)
        last = msgs[-1]
        text = getattr(last, "text", None)
        text = text() if callable(text) else text
        return text or str(last.content)

    def design(self, cmd: str, **kw) -> str:
        return run_design(self.ctx, cmd, **kw).text()

    def stage(self, cmd: str):
        """One cgbuild stage (bonded, build, test, finalize) on this molecule folder."""
        return call(self.moldir, cgbuild.COMMANDS[cmd], SimpleNamespace(moldir=str(self.moldir)), tag=f"cgbuild.{cmd}")

    # ------------------------------------------------------------ deterministic nodes
    def preflight(self, s: MolState) -> dict:
        if not Path(s["aa_topology"]).is_file():
            return {"status": "blocked", "failure": f"AA topology not found: {s['aa_topology']}",
                    **self._event("preflight: blocked")}
        return self._event("preflight: AA topology found")

    def intake(self, s: MolState) -> dict:
        a = SimpleNamespace(moldir=str(self.moldir), smiles=s["smiles"], id=s["mol_id"], name=s["name"], cls="",
                            stereo_note="", aa_topology=s["aa_topology"], aa_engine="", aa_charge_model="")
        r = call(self.moldir, cgbuild.cmd_input, a, tag="cgbuild.input")
        if not r.ok:
            return {"status": "blocked", "failure": "cgbuild input failed:\n" + r.text()[-3000:], **self._event("intake: failed")}
        model = "replay" if self.mode == "replay" else self.cfg.model_for("mapping")
        init = self.design("init", agent="langgraph-harness", model=model)
        if init.startswith("[exit"):
            return {"status": "blocked", "failure": "design init failed:\n" + init[-3000:], **self._event("intake: init failed")}
        return {"init_output": init, "attempts": {}, "repairs": 0, **self._event("intake: input frozen, design initialised")}

    def mapping_gate(self, s: MolState) -> dict:
        des = _rjson(self.moldir / "decisions/design.json") or {}
        att = dict(s.get("attempts") or {})
        if des.get("chosen_candidate"):
            pick, chosen = des.get("pipeline_choice"), des["chosen_candidate"]
            how = (" (no supplied partition: recorded by the mapping agent)" if not pick else
                   " (pipeline's choice confirmed)" if chosen == pick else f" (overrides the pipeline's {pick})")
            return {"feedback": "", **self._event(f"mapping gate: candidate {chosen} chosen{how}")}
        att["mapping"] = att.get("mapping", 0) + 1
        fb = ("No candidate was chosen. Record candidates with design_candidate and choose one with design_choose "
              "before finishing. Current design:\n" + self.design("show"))
        upd = {"attempts": att, "feedback": fb, **self._event(f"mapping gate: no choice (attempt {att['mapping']})")}
        return upd if self._retries_left(att["mapping"]) else self._gate_blocked(upd, "mapping", fb)

    def typing_gate(self, s: MolState) -> dict:
        r = run_design(self.ctx, "check")
        att = dict(s.get("attempts") or {})
        if r.ok:
            return {"feedback": "", **self._event("typing gate: design complete")}
        att["typing"] = att.get("typing", 0) + 1
        fb = "design_check reports:\n" + r.text()
        upd = {"attempts": att, "feedback": fb, **self._event(f"typing gate: incomplete (attempt {att['typing']})")}
        return upd if self._retries_left(att["typing"]) else self._gate_blocked(upd, "typing", fb)

    def _retries_left(self, failed: int) -> bool:
        """Whether the graph sends the run back to the agent after a gate failed `failed` times (graph.py:
        after_mapping, after_typing; replay has no agent to send it back to)."""
        return self.mode == "llm" and failed <= self.cfg.limit("gate_retries")

    def _gate_blocked(self, upd: dict, step: str, feedback: str) -> dict:
        """A gate out of retries ends the run as blocked (the graph routes it to the report), with what it reported."""
        return {**upd, "status": "blocked", "failure": f"{step} gate: no retries left. {feedback}"[:3000],
                "events": upd["events"] + [f"{step} gate: no retries left (blocked)"]}

    def bonded_build(self, s: MolState) -> dict:
        r = self.stage("bonded")
        if not r.ok:
            fail = _rjson(self.moldir / "decisions/bonded_failure.json")
            return {"status": "blocked", "stage_failed": "bonded",
                    "failure": "stage 4 failed:\n" + (json.dumps(fail, indent=1) if fail else r.text()[-3000:]),
                    **self._event("bonded: failed")}
        r = self.stage("build")
        static = _rjson(self.moldir / "test/static_checks.json") or {"checks": []}
        fails = [c for c in static["checks"] if c.get("result") == "fail"]
        if not r.ok or fails:
            txt = (f"cgbuild build exit {r.code}\n{r.text()[-1500:]}\n" if not r.ok else "") + \
                  "failed static checks:\n" + json.dumps(fails, indent=1, default=str)
            return {"stage_failed": "build", "failure": _clip(txt, 6000),
                    **self._event(f"build: {len(fails)} static check(s) failed")}
        bonded = _rjson(self.moldir / "decisions/bonded.json") or {}
        flags = sorted({f.get("flag", "?") if isinstance(f, dict) else str(f) for f in bonded.get("flags") or []})
        return {"stage_failed": "", "failure": "",
                **self._event("bonded + build: ok" + (f"; bonded flags: {', '.join(flags)} (decisions/bonded.json)"
                                                     if flags else ""))}

    def test(self, s: MolState) -> dict:
        """GROMACS checks. The test is not deterministic (thread-parallel sums), so a failure is run again with
        random_seed + 1 and + 2 before repair; a model that passes with any seed continues, and the attempts
        (test/retries.json) become a flagged check in validation.json."""
        attempts, seed0 = [], int(self.cfg.env["random_seed"])
        for k in range(cgbuild.TEST_RETRY_SEEDS + 1):
            seed = seed0 + k
            r = call(self.moldir, cgbuild.cmd_test, SimpleNamespace(moldir=str(self.moldir), seed=seed), tag=f"cgbuild.test seed {seed}")
            exe = _rjson(self.moldir / "test/execution.json") or {}
            steps = {st.get("stage"): st.get("result") for st in exe.get("steps", [])}
            ok = r.ok and all(steps.get(x) == "pass" for x in ("em", "eq1", "eq2", "smoke"))
            attempts.append({"seed": seed, "stages": steps, "passed": ok})
            if ok:
                break
        cgbuild.wjson(self.moldir / "test/retries.json", {"attempts": attempts, "passed": ok,
                      "note": "a failed test is repeated with other seeds before repair; GROMACS runs are not bit-reproducible"})
        if ok:
            how = "" if len(attempts) == 1 else f" with seed {attempts[-1]['seed']} after {len(attempts) - 1} failed seed(s): marginally stable"
            return {"stage_failed": "", "failure": "", **self._event(f"test: all stages pass {steps}{how}")}
        brief = {k: v for k, v in exe.items() if k in ("steps", "geometry_smoke")}
        return {"stage_failed": "test", "failure": _clip(f"cgbuild test exit {r.code}; failed with {len(attempts)} seeds "
                                                          f"({', '.join(str(x['seed']) for x in attempts)}); last stages {steps}\n"
                                                          + json.dumps(brief, indent=1, default=str), 6000),
                **self._event(f"test: failed with {len(attempts)} seeds {steps}")}

    def finalize(self, s: MolState) -> dict:
        r = self.stage("finalize")
        ev = [f"finalize: exit {r.code}"]
        if self.cfg.raw.get("run_multi_seed", True) and (self.moldir / "model/molecule.itp").exists():
            m = call(self.moldir, multi_seed_check.check, self.moldir / "multi_seed", [self.moldir], tag="multi_seed")
            ev.append(f"multi_seed: exit {m.code}")
        if self.cfg.raw.get("run_sasa", True) and (self.moldir / "bonded/ensemble_beads.npz").exists():
            m = call(self.moldir, sasa_check.check, self.moldir / "sasa", [self.moldir], tag="sasa")
            ev.append(f"sasa: exit {m.code}")
        val = _rjson(self.moldir / "validation.json") or {}
        status = val.get("status", s.get("status") or "not_finalized")
        record_extra_checks(self.moldir)
        ev.append(prune_outputs(self.moldir, status == "execution_checked"))
        return {"status": status, "events": ev}

    # ------------------------------------------------------------ agent nodes
    def _fb(self, s: MolState) -> str:
        return f"\n\n# Feedback from the pipeline (fix this first)\n{s['feedback']}" if s.get("feedback") else ""

    def research(self, s: MolState) -> dict:
        # deterministic, no agent: open and annotate the references later steps need, record the supplied partitions
        out = self.design("research")
        if out.startswith("[exit"):
            return {"status": "blocked", "failure": f"research failed:\n{out[:3000]}", "evidence": "",
                    **self._event("research: failed (blocked)")}
        n = out.count("\n  why: ")
        upd = {"evidence": out, **self._event(f"research: {n} references opened and annotated")}
        des = _rjson(self.moldir / "decisions/design.json") or {}
        if not des.get("pipeline_choice"):     # the mapping agent records its own partitions (profile mapping_open)
            upd["events"] = upd["events"] + ["research: no complete partition within the rules; the mapping agent records its own"]
        return upd

    def mapping(self, s: MolState) -> dict:
        des = _rjson(self.moldir / "decisions/design.json") or {}
        pick = des.get("pipeline_choice")
        if pick:
            ids = [c["id"] for c in des.get("mapping_candidates", []) if c.get("proposed_by") == "pipeline"]
            head = (f"# The pipeline has supplied {', '.join(ids)} and chosen {pick}\n{des.get('selection_rationale')}\n"
                    f"Confirm it (finish without changing the choice) or choose another of {', '.join(ids)} with "
                    f"design_choose and your reason. You cannot record a partition of your own.\n\n")
            shown, profile = "The supplied partitions (prepared by the pipeline)", "mapping"
        else:
            head = ("# The pipeline supplied NO partition\nIts search found no complete partition within the mapping rules "
                    "(the best incomplete ones are below, with the atoms they leave uncovered). Record up to three "
                    "partitions of your own with design_candidate and choose one with design_choose.\n\n")
            shown, profile = "The best incomplete partitions the pipeline found", "mapping_open"
        task = (f"Molecule {s['mol_id']} ({s['name']}), SMILES {s['smiles']}.\n\n{head}# Atom table\n{self.design('atoms')}\n\n"
                f"# {shown}\n{self.design('propose')}\n\n"
                f"# Evidence from the research step\n{s.get('evidence', '')}{self._fb(s)}")
        ans = self.run_agent("mapping", task, "mapping_model_calls", profile=profile)
        return {"mapping_summary": ans, **self._event(f"mapping ({profile}): done")}

    def typing(self, s: MolState) -> dict:
        des = _rjson(self.moldir / "decisions/design.json") or {}
        cand = next((c for c in des.get("mapping_candidates", []) if c["id"] == des.get("chosen_candidate")), None)
        # only what typing records: bead names and atoms, and the virtual sites. The per-bead typing information is in
        # the evidence below; the candidate's ranking details (source, exactness, size, SASA) stay in design.json
        beads = cand and {"id": cand["id"], "beads": [{"name": b["name"], "members": b["members"]} for b in cand["beads"]],
                          "virtual_sites": des.get("virtual_sites", [])}
        task = (f"Molecule {s['mol_id']} ({s['name']}), SMILES {s['smiles']}.\n\n# Atom table\n{self.design('atoms')}\n\n"
                f"# Chosen candidate (record exactly these beads)\n{json.dumps(beads)}\n\n"
                f"# Evidence per bead (prepared by the pipeline: rung-1 precedents and the method records that apply)\n"
                f"{self.design('evidence')}\n\n"
                f"# Mapping step's summary\n{s.get('mapping_summary', '')}\n\n"
                f"# Evidence summary\n{s.get('evidence', '')}{self._fb(s)}")
        ans = self.run_agent("typing", task, "typing_model_calls")
        return {"typing_summary": ans, **self._event("typing: done")}

    def repair(self, s: MolState) -> dict:
        n = s.get("repairs", 0) + 1
        task = (f"Repair {n} of at most {self.max_repairs} for molecule {s['mol_id']} ({s['name']}), SMILES {s['smiles']}.\n\n"
                f"# What failed (stage: {s.get('stage_failed')})\n{s.get('failure', '')}\n\n# Current design\n{self.design('show')}\n\n"
                f"# Evidence per bead of the chosen candidate\n{self.design('evidence')}")
        ans = self.run_agent("repair", task, "repair_model_calls")
        return {"repairs": n, "feedback": "", **self._event(f"repair {n}: {ans[:300]}")}

    def replay(self, s: MolState) -> dict:
        """Re-issue a recorded design_log.jsonl through the same tools the agents use (no LLM)."""
        tools = {t.name: t for t in make_design_tools(self.ctx)}
        n_ok, errors = 0, []
        for line in Path(s["replay_log"]).read_text().splitlines():
            rec = json.loads(line)
            if rec["command"] == "init":
                continue
            tool = tools[f"design_{rec['command']}"]
            fields = tool.args_schema.model_fields
            args = {k: v for k, v in rec["args"].items() if k in fields}
            out = tool.invoke(args)
            if str(out).startswith("[exit") and rec["command"] != "check":
                errors.append(f"{rec['command']}: {str(out)[:400]}")
            else:
                n_ok += 1
        return {"evidence": "replayed", "mapping_summary": "replayed",
                **self._event(f"replay: {n_ok} commands ok, {len(errors)} errors" + ("".join("\n  " + e for e in errors)))}

    def report(self, s: MolState) -> dict:
        md = self.moldir
        parts = {"report.md": (md / "report.md")}      # it ends with the multi-seed and SASA results (record_extra_checks)
        rec = [f"Pipeline events:\n" + "\n".join(s.get("events", [])), f"Status: {s.get('status')}",
               f"Repairs: {s.get('repairs', 0)}"]
        if s.get("failure"):
            rec.append(f"Last failure:\n{s['failure']}")
        for k, p in parts.items():
            if p is not None and p.exists():
                rec.append(f"# {k}\n{_clip(p.read_text(), 12000)}")
        bonded = _rjson(md / "decisions/bonded.json")
        if bonded:
            rec.append(f"# bonded.json flags\n{json.dumps(bonded.get('flags'), indent=1, default=str)}")
        records = "\n\n".join(rec)
        if self.mode == "llm" and self.cfg.raw.get("run_report_agent", True):
            from .models import chat_model
            model = chat_model(self.cfg, self.cfg.model_for("report"))
            tracer = JsonlTracer(self.trace_path, "report")
            try:
                msg = model.invoke([SystemMessage(system_prompt(self.cfg.prompts, "report")), HumanMessage(records)],
                                   config={"callbacks": [tracer]})
                text = msg.text() if callable(getattr(msg, "text", None)) else (msg.text or str(msg.content))
            except Exception as e:
                text = f"[report model failed: {type(e).__name__}: {e}]\n\n{records}"
        else:
            text = records
        (md / "harness").mkdir(exist_ok=True)
        (md / "harness/final_message.md").write_text(text + "\n")
        return {"final_message": text, **self._event("report: final message written")}
