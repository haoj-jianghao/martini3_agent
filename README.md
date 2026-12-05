# Martini harness

Builds a Martini 3 coarse-grained GROMACS model of **one molecule** from its SMILES, with LLM agents on OpenRouter orchestrated by LangGraph and LangChain. The LLM agents make the chemical decisions on mapping and bead types; a repair agent can revise them if the model fails, and a report agent summarizes the run. Every deterministic calculation and check is done by the harness. 

The harness builds candidate mapping partitions by exact-cover search over beads from reference molecules (from the Martini Bible, the Martini 3 small-molecule library, etc.), ranks them, and chooses the best (P1). It also supplies the partitions of two other mapping structures (P2 and P3)  as alternatives; the mapping agent reviews P1 and may choose P2 or P3 with a stated reason. If no complete partition exists, the mapping agent records its own. Once the mapping is decided, a typing agent chooses each bead's type from the typing evidence for that bead: its size, its precedents and their surroundings, the matching chemical groups of the Martini 3 papers. For a bead with neither, the typing agent uses an estimated logP of the bead (Crippen logP from RDKit) to decide the typing.

After mapping and typing are done, the bonded parameters are determined by Boltzmann inversion of an atomistic MD trajectory (implicit solvent, 8 replicas, 500 ps in total), which gives a simulation-ready GROMACS topology. A repair agent acts only if the model fails to build, or its GROMACS test still fails after reruns with other random seeds.

An open-router API key is needed to run the workflow (more details in Setup). A free model such as nvidia/nemotron, which has per-minute/per-day limits, can be used (still requires an API key). Since the LLM agents mainly select the mapping and bead types, less advanced models such as GPT6-Luna or Claude-Haiku-5.5 are sufficient. On the molecules tested, the cost to parameterize one small molecule into a GROMACS-ready topology with GPT6-Luna is about $0.01 or less; drug-sized molecules with Claude-Haiku-5.5 cost $0.03-0.06. 

## Setup

Requirements:
- Python 3.12 with RDKit, NumPy, SciPy, tqdm, `langchain` 1.5, `langgraph` 1.2 and `langchain-openrouter` 0.2.9. For example:
  ```bash
  conda create -n martini -c conda-forge python=3.12 rdkit numpy scipy tqdm
  conda activate martini
  pip install "langchain>=1.5" "langgraph>=1.2" "langchain-openrouter>=0.2.9"
  ```
- GROMACS, for the test simulations of the finished model. `environment.json` calls `gmx` on `PATH`. If your installation uses another command or path, set `gromacs_command` there.
- An OpenRouter API key: export `OPENROUTER_API_KEY=YOUR_OPENROUTER_APIKEY`, or put that line in a `.env` file in the repository root.

Configuration:
- `environment.json` holds the paths to the bundled references and force-field files (resolved relative to its own directory), the GROMACS command, the random seed and some MD settings.
- `config/*.json` choose the LLM for each agent node, plus the limits:
  - `config/haiku.json`: `anthropic/claude-haiku-5.5`.
  - `config/luna.json`: `openai/gpt-6-luna`, at 20 requests a minute.
  - `config/nemotron.json`: the free `nvidia/nemotron-3-ultra-550b-a55b:free`.
  - `config/harness.json`: free models with fallbacks. Free models have per-minute and per-day limits and change often.

  In a config, `models.default` sets the model of every node, `models.<node>` overrides one node, and `models.fallbacks` are tried in order when a call fails.

## Running

Run from the repository root, with the interpreter above. Each molecule needs its SMILES and an all-atom OPLS-AA topology in GROMACS format (`.top`, or a self-contained `.itp`), which can be obtained using LigParGen. `#include` files are expanded.

```bash
# Build one molecule (aspirin with Haiku 5.5)
python -m martini_harness.cli run --config config/haiku.json --label haiku55 \
    --id ASPR --name aspirin --smiles 'CC(=O)OC1=CC=CC=C1C(=O)O' --aa-topology path/to/aspirin.itp
```

`--id` names the molecule folder and the model, `--label` prefixes the run folder.

Each run writes `runs/<label>-<UTC>/<ID>/`. The model is in `model/`: `molecule.itp`, `molecule.gro` and a drawing of the mapping (`mapping.svg`). 

The run ends with a status line:
- `execution_checked`: the model passed the GROMACS tests.
- `preprocessed`: the model was built and GROMACS preprocessed it, but an MD stage or a check did not pass.
- `constructed_unexecuted`: the model was built, but GROMACS could not preprocess it.
- `blocked`: no usable model: the build stopped (e.g. the mapping or typing ran out of retries) or the model failed a static check. The reason is in `harness/final_message.md` and `harness/events.log`; the run prints these paths.



## References for the agents and the harness

All references are under `references/`. Runs read only these files and the prepared indexes built from them.

- **Force field:** Martini 3.0.0 force-field files (core, solvents, ions), Martini water coordinates, and the production `.mdp` settings.
- **Reference models (mapping and typing precedents):**
  - The Martini 3 small-molecule library: 176 models, with their `.ndx` atom mappings, and the polyply PEO building blocks.
  - The 74 molecules of the Martini 3.0.0 force-field files.
  - The Martini Bible: 334 entries with CGSmiles mappings.
- **Method documents:**
  - Souza et al. 2021 (Martini 3), article and SI, including the mapping rules of SI section C and the bead-type tables 17-19 and 24/25.
  - Alessandri et al. 2022 (Martini 3 small molecules), article and SI, including Table 1 building blocks.
  - Grunewald et al. 2022 (polyply), article and SI.
  - The Martini tutorial on parameterizing a new small molecule.

## Octanol/water partition benchmark

Martini 3 models were built for 40 small molecules with the harness, using GPT-6 Luna as the agent. All 40 builds passed the execution check without repairs, for a total model cost of $0.19. Diazepam was later rebuilt with the current typing of beads without precedent (logP error +2.70 before, +0.86 after); the other 39 models are unchanged. Against experiment, the MAE is 0.60 log units over all 40 molecules (RMSE 0.76, R² 0.73). 5 out of 40 molecules are off by more than 1 log unit: coumarin, camphor, cyclohexanone, diethyl phthalate, and 1-decanol. Calculated vs experimental logP for the 40 molecules:

<img src="./parity_readme.png" alt="logP parity plot, 40 molecules" width="500">

## Limits of this version

- One molecule per run.
- An all-atom OPLS-AA topology must be supplied for each molecule. It can be obtained using LigParGen. Currently, only OPLS force field is supported. 
