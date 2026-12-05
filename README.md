# Martini harness

Builds a Martini 3 coarse-grained GROMACS model of **one molecule** from its SMILES, with LLM agents on OpenRouter orchestrated by LangGraph and LangChain. The LLM agents make the chemical decisions on mapping and bead types. Every deterministic calculation and check is done by the harness. 

The harness builds candidate mapping partitions by exact-cover search over beads from reference molecules (from the Martini Bible, the Martini 3 small-molecule library, etc.) and ranks them. It supplies the three best complete partitions to the mapping agent, which chooses among these three only. Once the mapping is decided, a typing agent chooses each bead's type from the typing evidence for that bead: its size, its precedents and their surroundings.

After mapping and typing are done, the bonded parameters are determined by Boltzmann inversion of an atomistic 500-ps MD trajectory, which gives a simulation-ready GROMACS topology. A repair agent acts only if a GROMACS test run fails.

An open-router API key is needed to run the workflow (more details in Setup). A free model such as nvidia/nemotron, which has per-minute/per-day limits, can be used (still requires an API key). Since LLM agents are only asked to select mapping and typing, less advanced models such as GPT6-Luna or Claude-Haiku-5.5 are sufficient. On most of the molecules tested, the cost to parameterize one molecular model into GROMACS ready topology, using GPT6-Luna, is around $0.02. 

## Setup

Requirements:
- Python 3.12 with RDKit, NumPy, SciPy, tqdm, `langchain` 1.5, `langgraph` 1.2 and `langchain-openrouter` 0.2.9. For example:
  ```bash
  conda create -n martini -c conda-forge python=3.12 rdkit numpy scipy tqdm
  conda activate martini
  pip install "langchain>=1.5" "langgraph>=1.2" "langchain-openrouter>=0.2.9"
  ```
- GROMACS, for the test simulations of the finished model. `environment.json` calls `gmx` on `PATH`. If your installation uses another command or path, set `gromacs_command` there.
- An OpenRouter API key: export `OPENROUTER_API_KEY=YOUR_OPENROUTER_APIKEY`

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
# Build one molecule (cyclohexanone with Haiku 5.5: about 70 s and cost around $2 cents)
python -m martini_harness.cli run --config config/haiku.json --label haiku55 \
    --id ASPR --name aspirin --smiles 'CC(=O)OC1=CC=CC=C1C(=O)O' --aa-topology path/to/aspirin.itp
```

`--id` names the molecule folder and the model, `--label` prefixes the run folder.

Each run writes `runs/<label>-<UTC>/<ID>/`. The model is in `model/`: `molecule.itp`, `molecule.gro` and a drawing of the mapping (`mapping.svg`). 

The run ends with a status line:
- `execution_checked`: the model passed the GROMACS tests.
- `preprocessed`: the model was built, but a check did not pass.
- `blocked`: no model could be built. The reason is in `report.md`.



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

Martini 3 models were built for 40 small molecules with the harness, using GPT-6 Luna as the agent. All 40 builds passed the execution check without repairs, for a total model cost of $0.19.  Against experiment, the MAE is 0.65 log units over all 40 molecules (RMSE 0.86, R² 0.70). 6 out of 40 molecules are off by more than 1 log unit: diazepam, coumarin, camphor, cyclohexanone, diethyl phthalate, and 1-decanol. Calculated vs experimental logP for the 40 molecules 

<img src="./parity_readme.png" alt="logP parity plot, 40 molecules" width="500">

## Limits of this version

- One molecule per run.
- An all-atom OPLS-AA topology must be supplied for each molecule. It can be obtained using LigParGen. Currently, only OPLS force field is supported. 
