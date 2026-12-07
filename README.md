# Conditional Molecular Generation with Qwen3.8-Flash-Next

Zero-shot conditional molecular generation using vLLM and the `Inferact/Qwen3.8-Flash-Next-NVFP4` checkpoint.

The project generates molecules conditioned on four molecular properties:

- LogP
- Topological polar surface area (TPSA)
- Synthetic accessibility score (SAS)
- Quantitative estimate of drug-likeness (QED)

The generation runner is designed to initialize **one shared vLLM engine** and reuse it for all eight experiments in a single process.

## Repository layout

```text
qwen_flash/
├── README.md
└── qwen_flash_next/
    ├── configs/
    │   ├── logp_zero_shot.json
    │   ├── tpsa_zero_shot.json
    │   ├── sas_zero_shot.json
    │   ├── qed_zero_shot.json
    │   ├── tpsa_sas_zero_shot.json
    │   ├── sas_logp_zero_shot.json
    │   ├── tpsa_logp_zero_shot.json
    │   └── logp_sas_tpsa_zero_shot.json
    ├── src/
    │   ├── build_manifest.py
    │   ├── common.py
    │   ├── prompting_conditional.py
    │   └── generate_vllm.py
    ├── manifests/
    ├── outputs/
    ├── logs/
    └── evaluation/
```

## Model and inference configuration

| Setting | Value |
|---|---|
| Checkpoint | `Inferact/Qwen3.8-Flash-Next-NVFP4` |
| Weight quantization | NVFP4 |
| Compute dtype | `bfloat16` |
| Inference backend | vLLM |
| Tensor parallel size | 1 |
| Maximum model length | 4096 |
| Maximum sequences | 4 |
| Maximum batched tokens | 4096 |
| Generation batch size | 4 |
| GPU memory utilization | 0.90 |
| Prefix caching | Enabled |
| Language-model-only mode | Enabled |

These settings mirror the earlier unconditional-generation configuration. Actual loading feasibility depends on the selected GPU, available VRAM, host RAM, vLLM version, and supported kernels. In the current configs, `minimum_gpu_memory_gb` is set to `0`, which disables the project's custom VRAM threshold check. It does **not** mean that the model requires zero GPU memory.

## Experiments

Each experiment plans 1,000 generations, for 8,000 generations total.

| Experiment | Conditional properties | Number of target combinations |
|---|---|---:|
| LogP | LogP | 3 |
| TPSA | TPSA | 3 |
| SAS | SAS | 3 |
| QED | QED | 3 |
| TPSA + SAS | TPSA, SAS | 9 |
| SAS + LogP | SAS, LogP | 9 |
| TPSA + LogP | TPSA, LogP | 9 |
| LogP + SAS + TPSA | LogP, SAS, TPSA | 8 |

The single-property target values are:

- LogP: `2.0`, `4.0`, `6.0`
- TPSA: `40.0`, `80.0`, `120.0`
- SAS: `2.0`, `3.0`, `4.0`
- QED: `0.3`, `0.5`, `0.7`

The two-property experiments use all nine combinations of their respective target values. The three-property experiment uses the eight fixed target combinations stored in its JSON configuration.

All experiments are zero-shot. No demonstrations, reference molecules, or dataset-derived targets are used by the fixed-target manifest builder.

## Environment setup

Run inference in a Linux environment with a compatible NVIDIA CUDA GPU.

The project was prepared against Python 3.11 and vLLM 0.34.0. Install dependencies in the GPU environment from the `qwen_flash_next` directory:

```bash
cd qwen_flash_next

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-vllm.txt
```

`requirements-vllm.txt` contains:

```text
vllm==0.34.0
rdkit>=2024.9.1
```

Use a CUDA-compatible PyTorch/vLLM installation appropriate for the selected GPU. Do not replace it with a CPU-only PyTorch build.

## Hugging Face cache

Use a persistent disk volume for the model cache so the checkpoint does not need to be downloaded again when the instance is restarted. For example:

```bash
mkdir -p /workspace/hf-cache

export HF_HOME=/workspace/hf-cache
export HF_HUB_CACHE="$HF_HOME/hub"
```

Choose a path on the persistent volume attached to the GPU instance. The model is loaded from the Hugging Face Hub if it is not already present in the cache.

## Build the job manifests

The manifest builder creates jobs from fixed target values and does not require a GuacaMol dataset.

From the repository root:

```bash
cd qwen_flash_next

for config in configs/*_zero_shot.json; do
    echo "Building manifest: $config"
    python src/build_manifest.py --config "$config" || exit 1
done
```

For each experiment, this creates:

- `manifests/<experiment>_zero_shot_targets.json`
- `manifests/<experiment>_zero_shot_jobs.jsonl`

Expected result: eight job manifests with 1,000 jobs each, for 8,000 jobs total.

## Validate without loading the model

From `qwen_flash_next`:

```bash
python src/generate_vllm.py --dry-run
```

The dry run validates the eight configurations, checks the manifests, counts pending jobs, and exits without importing the GPU inference stack or loading model weights.

Expected initial summary:

```text
Experiments: 8
Model: Inferact/Qwen3.8-Flash-Next-NVFP4
Total selected jobs: 8000
Pending jobs: 8000
Dry run passed. The model was NOT loaded.
```

The pending count will decrease as results are generated.

## Run all experiments

From `qwen_flash_next`:

```bash
python src/generate_vllm.py
```

The runner performs the following steps:

1. Loads the eight experiment configurations and their job manifests.
2. Checks that the checkpoint, compute dtype, shared vLLM settings, and sampling parameters match.
3. Identifies jobs that do not already have output records.
4. Initializes one vLLM `LLM` engine and retrieves its tokenizer once.
5. Processes the eight experiments sequentially in batches of four, reusing the same engine and tokenizer.
6. Appends each result to that experiment's own JSONL output file.

The model is not reloaded when the runner moves from one experiment to the next. A new model initialization is required only when the Python process is started again.

### Limit the number of jobs per experiment

For a limited run, use `--limit`. For example:

```bash
python src/generate_vllm.py --limit 10
```

This selects at most ten jobs from each experiment. It does not change the stored manifests.

### Print raw model responses

```bash
python src/generate_vllm.py --debug
```

## Resume after interruption

Each output record contains a `job_id`. At startup, the runner reads each experiment's output file and skips jobs whose IDs are already present.

After an interruption, rerun:

```bash
python src/generate_vllm.py
```

Completed jobs are skipped and pending jobs are generated. The model is initialized once for that new process and reused across all remaining experiments.

## Output files

The eight experiment-specific output paths are defined in the corresponding JSON files under `configs/`. They are stored under `outputs/`.

Each JSONL record includes the job ID, experiment, target properties, target values, seed, prompt, raw model output, extracted SMILES, canonical SMILES, validity, measured descriptors, sampling parameters, and timestamp.

## Molecular property calculation

RDKit is used to parse and canonicalize generated SMILES and calculate:

| Property | Descriptor implementation |
|---|---|
| LogP | RDKit Crippen `MolLogP` |
| TPSA | RDKit `CalcTPSA` |
| SAS | RDKit Ertl synthetic accessibility score (`sascorer`) |
| QED | RDKit `QED.qed` |

Invalid SMILES are retained in the output with `valid: false` and an empty canonical SMILES value.

## Source files

| File | Purpose |
|---|---|
| `src/build_manifest.py` | Builds fixed-target JSON and JSONL job manifests |
| `src/common.py` | Property calculations, SMILES parsing, record creation, and JSONL utilities |
| `src/prompting_conditional.py` | Formats the conditional system and user prompts using the tokenizer's chat template when available |
| `src/generate_vllm.py` | Validates experiments and runs all experiments through one shared vLLM engine |

## Important notes

- The selected checkpoint is `Inferact/Qwen3.8-Flash-Next-NVFP4`, not the BF16 checkpoint hosted under `Qwen/`.
- `bfloat16` is the configured compute dtype; the checkpoint weights remain NVFP4-quantized.
- Tensor parallel size is set to 1 to match the previous unconditional setup.
- The custom minimum-VRAM preflight is disabled in the current config (`minimum_gpu_memory_gb: 0`). Check the GPU offer and actual model compatibility before starting the full run.
- The process loads the model once per run, not once per experiment.
- Keep the Hugging Face cache on persistent storage to avoid repeated model downloads.
