# Martini harness (LangChain + LangGraph)

Builds a Martini 3 coarse-grained GROMACS model of **one molecule** from its SMILES, with LLM agents on OpenRouter orchestrated by LangGraph and LangChain. The LLM agents make the chemical decisions on mapping and bead types. Every deterministic calculation and check is done by the harness. 

The harness builds candidate mapping partitions by exact-cover search over beads from reference molecules (from the Martini Bible, the Martini 3 small-molecule library, etc.) and ranks them. It supplies the three best complete partitions to the mapping agent, which chooses among these three only. Once the mapping is decided, a typing agent chooses each bead's type from the typing evidence for that bead: its size, its precedents and their surroundings.

After mapping and typing are done, the bonded parameters are determined by Boltzmann inversion of an atomistic MD trajectory, which gives a simulation-ready GROMACS topology. A repair agent acts only if a GROMACS test run fails.

## Setup

Requirements:
- Python 3.12 with RDKit, NumPy, SciPy, tqdm, `langchain` 1.5, `langgraph` 1.2 and `langchain-openrouter` 0.2.9. For example:
  ```bash
  conda create -n martini -c conda-forge python=3.12 rdkit numpy scipy tqdm
  conda activate martini
  pip install "langchain>=1.5" "langgraph>=1.2" "langchain-openrouter>=0.2.9"
  ```
- GROMACS, for the test simulations of the finished model. `environment.json` calls `gmx` on `PATH`. If your installation uses another command or path, set `gromacs_command` there.
- An OpenRouter API key: export `OPENROUTER_API_KEY`, or put a line `OPENROUTER_API_KEY=...` in a `.env` file in the repository root. `.env` is git-ignored; keep it out of version control. A key exported only in `~/.bashrc` may not reach a non-interactive shell, so use `.env` or `bash -ic '...'` in that case.

Configuration:
- `environment.json` holds the paths to the bundled references and force-field files (resolved relative to its own directory), the GROMACS command, the random seed and the stage-4 settings. It works unchanged for a checkout of this repository.
- `config/*.json` choose the LLM for each agent node, plus the limits:
  - `config/haiku.json`: `anthropic/claude-haiku-5.5`.
  - `config/luna.json`: `openai/gpt-6-luna`, at 20 requests a minute.
  - `config/nemotron.json`: the free `nvidia/nemotron-3-ultra-550b-a55b:free`.
  - `config/harness.json`: free models with fallbacks. Free models have per-minute and per-day limits and change often.

  In a config, `models.default` sets the model of every node, `models.<node>` overrides one node, and `models.fallbacks` are tried in order when a call fails.

## Running

Run from the repository root, with the interpreter above. Each molecule needs its SMILES and an all-atom OPLS-AA topology in GROMACS format (`.top`, or a self-contained `.itp`), for example from LigParGen. `#include` files are expanded. The harness checks that the topology matches the SMILES before it starts.

```bash
# Build one molecule (cyclohexanone with Haiku 5.5: about 70 s and cost around $2 cents)
python -m martini_harness.cli run --config config/haiku.json --label haiku55 \
    --id CHXO --name cyclohexanone --smiles 'O=C1CCCCC1' --aa-topology path/to/cyclohexanone.top

# Let an LLM agent do the research step (by default it is a deterministic step)
python -m martini_harness.cli run --config config/haiku.json --research agent \
    --id CHXO --name cyclohexanone --smiles 'O=C1CCCCC1' --aa-topology path/to/cyclohexanone.top

# Replay the decisions of an earlier run through the graph (no LLM, no API cost)
python -m martini_harness.cli replay --id CHXO --name cyclohexanone --smiles 'O=C1CCCCC1' \
    --aa-topology path/to/cyclohexanone.top --log runs/<earlier run>/CHXO/decisions/design_log.jsonl

# Print the graph as Mermaid
python -m martini_harness.cli graph
```

`--id` names the molecule folder and the model, `--label` prefixes the run folder (default `llm` or `replay`), and `--runs-root` puts runs somewhere other than `runs/`.

Each run writes `runs/<label>-<UTC>/<ID>/`. The model is in `model/`: `molecule.itp`, `molecule.gro` and a drawing of the mapping (`mapping.svg`). A successful run (`execution_checked`) leaves only its results:
- `model/`: the model.
- `report.md`: a readable summary of the decisions and every check.
- `validation.json`: every check, including the multi-seed GROMACS runs and the SASA comparison.
- `decisions/`: the design and bonded records. `decisions/design_log.jsonl` is what `cli replay` reads.
- `input/`: the prepared molecule and the supplied topology.
- `manifest.json`: provenance, plus the run summary with its model usage (`harness_run`).
- `logs/`: the output of each GROMACS and stage-4 command, the run's event log (`events.log`, one line per node) and the report node's summary (`final_message.md`).

The working folders are removed at the end of a successful run: the GROMACS test runs (`test/`, `multi_seed/`, `sasa/`), the atomistic ensemble (`research/`) and the run's own records (`harness/`: every model and tool call, and the agent transcripts). A run that ends otherwise keeps them for diagnosis; `harness/events.log` has one line per node and `harness/trace.jsonl` every model and tool call.

At the end, the terminal shows the status, the model usage and the paths of the results.

The run ends with a status line:
- `execution_checked`: the model passed the GROMACS tests.
- `preprocessed`: the model was built, but a check did not pass.
- `blocked`: no model could be built. The reason is in `report.md`.

After the status line, the run prints its model usage: calls, input and output tokens, and the cost OpenRouter reported, per model. The same numbers are saved in `manifest.json` (`harness_run.model_usage`) after a successful run, and in `harness/run.json` otherwise.

The research step builds the atomistic ensemble (see below), which can take a few minutes for a large molecule. A progress bar shows it on the terminal.

The CLI exits 0 even when the run ends `blocked` or a node fails, so read the status line and `harness/events.log`.

## How the bonded parameters are determined

The bonded terms are computed by the harness after the mapping and bead types are fixed. The agents do not choose or edit them.

1. Generate an atomistic ensemble: The harness runs a short OPLS-AA molecular dynamics simulation of the molecule in implicit water (GBSA-OBC2), using the supplied topology. The simulation runs in NumPy, so no other MD engine is needed (8 replicas, 500 ps in total, at 298.15 K, with a frame every 0.5 ps).
2. Fitting by Boltzmann inversion to the atomistic ensemble
3. Stability rules for a 20 fs timestep:
   - Every force constant is capped, so that each term's vibration period is at least 10 steps of 20 fs.
   - An angle of a kept dihedral that could straighten below 5 kT becomes a restricted-bending angle (funct 10), so the dihedral cannot become singular.
   - Close 2nd and 3rd neighbours are excluded from the non-bonded interactions.

## References

All references are bundled under `references/`. Runs read only these files and the prepared indexes built from them, so nothing is downloaded.

- **Force field:** Martini 3.0.0 force-field files (core, solvents, ions), Martini water coordinates, and the production `.mdp` settings.
- **Reference models (mapping and typing precedents):**
  - The Martini 3 small-molecule library: 176 models, with their `.ndx` atom mappings, and the polyply PEO building blocks.
  - The 74 molecules of the Martini 3.0.0 force-field files.
  - The Martini Bible: 334 entries with CGSmiles mappings.
- **Method documents:**
  - Souza et al. 2021 (Martini 3), article and SI, including the mapping rules of SI section C and the bead-type tables 17-19 and 24/25.
  - Alessandri et al. 2022 (Martini 3 small molecules), article and SI, including Table 1 building blocks.
  - Grünewald et al. 2022 (polyply), article and SI.
  - The Martini tutorial on parameterizing a new small molecule.

The prepared indexes in `references/index/` list each reference model with its SMILES, beads, types and atom memberships. They also hold the method records: rules and table rows, each with its exact source lines. The agents' tools search these indexes and cite them. `manifest.json` records the hashes of the indexes and of the principal simulation inputs used by each run.

## Limits of this version

- One molecule per command.
- An all-atom OPLS-AA topology must be supplied for each molecule.
- Force-constant caps assume a 20 fs timestep. Stiff models (for example a fused saturated core with capped bonds) can fail at 40 fs.
