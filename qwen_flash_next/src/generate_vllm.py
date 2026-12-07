import argparse
import json
import math
import time
from pathlib import Path


from common import (
    ROOT,
    read_jsonl,
    append_jsonl,
    build_prompt,
    make_record,
)

from prompting_conditional import format_chat_prompt


def load_config(path):
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_experiments(config_dir, limit=None):
    config_files = sorted(config_dir.glob("*_zero_shot.json"))

    if len(config_files) != 8:
        raise RuntimeError(
            f"Expected 8 experiment configs, found {len(config_files)} "
            f"in {config_dir}"
        )

    experiments = []
    output_paths = set()

    for config_path in config_files:
        config = load_config(config_path)

        if len(config["experiments"]) != 1:
            raise ValueError(
                f"{config_path.name} must contain exactly one experiment."
            )

        if int(config["generation"].get("shots", 0)) != 0:
            raise ValueError(
                f"{config_path.name}: only zero-shot generation is supported."
            )

        experiment_name = next(iter(config["experiments"]))

        manifest_path = resolve_path(
            config["paths"]["job_manifest"]
        )
        output_path = resolve_path(
            config["paths"]["generation_output"]
        )

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Job manifest not found: {manifest_path}"
            )

        jobs = read_jsonl(manifest_path)

        if not jobs:
            raise ValueError(
                f"Job manifest is empty: {manifest_path}"
            )

        if any(
            job.get("experiment") != experiment_name
            for job in jobs
        ):
            raise ValueError(
                f"Unexpected experiment found in {manifest_path}"
            )

        if limit is not None:
            jobs = jobs[:limit]

        existing_records = read_jsonl(output_path)
        completed_ids = {
            record["job_id"] for record in existing_records
        }

        pending_jobs = [
            job for job in jobs
            if job["job_id"] not in completed_ids
        ]

        output_key = str(output_path.resolve()).lower()

        if output_key in output_paths:
            raise ValueError(
                f"Multiple experiments point to the same output: {output_path}"
            )

        output_paths.add(output_key)

        experiments.append({
            "name": experiment_name,
            "config": config,
            "config_path": config_path,
            "manifest_path": manifest_path,
            "output_path": output_path,
            "jobs": jobs,
            "pending_jobs": pending_jobs,
            "completed_count": len(completed_ids),
        })

    return experiments


def validate_shared_settings(experiments):
    first = experiments[0]["config"]

    model_id = first["model"]["model_id"]
    model_dtype = first["model"].get("dtype", "bfloat16")
    trust_remote_code = first["model"].get(
        "trust_remote_code", True
    )
    base_seed = int(first.get("seed", 42))

    engine_keys = [
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "enable_prefix_caching",
        "language_model_only",
        "batch_size",
        "cpu_offload_gb",
    ]

    sampling_keys = [
        "temperature",
        "top_p",
        "max_new_tokens",
        "do_sample",
        "repetition_penalty",
    ]

    reference_engine = first["vllm"]
    reference_sampling = first["generation"]

    for item in experiments:
        config = item["config"]

        if config["model"]["model_id"] != model_id:
            raise ValueError(
                f"Different model ID in {item['config_path'].name}"
            )

        if config["model"].get("dtype", "bfloat16") != model_dtype:
            raise ValueError(
                f"Different compute dtype in {item['config_path'].name}"
            )

        if config["model"].get(
            "trust_remote_code", True
        ) != trust_remote_code:
            raise ValueError(
                f"Different trust_remote_code setting in "
                f"{item['config_path'].name}"
            )

        if int(config.get("seed", 42)) != base_seed:
            raise ValueError(
                f"Different base seed in {item['config_path'].name}"
            )

        for key in engine_keys:
            expected = reference_engine.get(key)
            actual = config["vllm"].get(key)

            if actual != expected:
                raise ValueError(
                    f"Shared engine setting '{key}' differs in "
                    f"{item['config_path'].name}: "
                    f"{actual!r} != {expected!r}"
                )

        for key in sampling_keys:
            expected = reference_sampling.get(key)
            actual = config["generation"].get(key)

            if actual != expected:
                raise ValueError(
                    f"Sampling setting '{key}' differs in "
                    f"{item['config_path'].name}: "
                    f"{actual!r} != {expected!r}"
                )

    engine_config = first["vllm"]

    tp = int(engine_config.get("tensor_parallel_size", 1))
    batch_size = int(engine_config.get("batch_size", 4))
    max_num_seqs = int(engine_config.get("max_num_seqs", 4))
    gpu_util = float(
        engine_config.get("gpu_memory_utilization", 0.9)
    )

    if tp < 1:
        raise ValueError("tensor_parallel_size must be positive.")

    if batch_size < 1 or batch_size > max_num_seqs:
        raise ValueError(
            "batch_size must be positive and cannot exceed max_num_seqs."
        )

    if not 0 < gpu_util <= 1:
        raise ValueError(
            "gpu_memory_utilization must be in the interval (0, 1]."
        )

    return model_id


def preflight(engine_config):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Request a GPU allocation first."
        )

    gpu_count = torch.cuda.device_count()
    tp = int(engine_config.get("tensor_parallel_size", 1))

    if gpu_count < tp:
        raise RuntimeError(
            f"Requested TP={tp}, but only {gpu_count} GPUs are visible."
        )

    print("\nVisible GPUs:", gpu_count)
    print("Tensor parallel size:", tp)

    for index in range(gpu_count):
        props = torch.cuda.get_device_properties(index)
        memory_gb = props.total_memory / (1024 ** 3)

        print(
            f"GPU {index}: {props.name} | {memory_gb:.1f} GiB"
        )

    minimum_vram = float(
        engine_config.get("minimum_gpu_vram_gb", 0)
    )

    print("Configured minimum VRAM preflight:", minimum_vram, "GiB")

    if minimum_vram <= 0:
        print(
            "Note: GPU-memory threshold check is disabled, "
            "matching the previous unconditional configuration."
        )


def load_engine(config, model_id):
    global torch, vllm, LLM, SamplingParams

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    print("\nPyTorch:", torch.__version__)
    print("vLLM:", vllm.__version__)
    print("Model:", model_id)

    model_config = config["model"]
    engine_config = config["vllm"]

    preflight(engine_config)

    engine_kwargs = {
        "model": model_id,
        "trust_remote_code": bool(
            model_config.get("trust_remote_code", True)
        ),
        "dtype": model_config.get("dtype", "bfloat16"),
        "tensor_parallel_size": int(
            engine_config.get("tensor_parallel_size", 1)
        ),
        "max_model_len": int(
            engine_config.get("max_model_len", 4096)
        ),
        "max_num_seqs": int(
            engine_config.get("max_num_seqs", 4)
        ),
        "max_num_batched_tokens": int(
            engine_config.get("max_num_batched_tokens", 4096)
        ),
        "gpu_memory_utilization": float(
            engine_config.get("gpu_memory_utilization", 0.9)
        ),
        "enable_prefix_caching": bool(
            engine_config.get("enable_prefix_caching", True)
        ),
        "language_model_only": bool(
            engine_config.get("language_model_only", True)
        ),
        "seed": int(config.get("seed", 42)),
        "runner": "generate",
    }

    cpu_offload = float(
        engine_config.get("cpu_offload_gb", 0)
    )

    if cpu_offload > 0:
        engine_kwargs["cpu_offload_gb"] = cpu_offload

    print("\n" + "=" * 65)
    print("INITIALIZING SHARED VLLM ENGINE")
    print("This is the only model initialization in this run.")
    print("=" * 65)

    llm = LLM(**engine_kwargs)
    tokenizer = llm.get_tokenizer()

    print("\nShared vLLM engine initialized successfully.")
    print("Tokenizer:", type(tokenizer).__name__)

    return llm, tokenizer


def prepare_prompt(tokenizer, job):
    prompt = build_prompt(
        job["properties"],
        job["targets"]
    )

    formatted_prompt, add_special_tokens = format_chat_prompt(
        tokenizer,
        prompt,
        properties=job.get("properties"),
        targets=job.get("targets"),
    )

    encoded = tokenizer(
        formatted_prompt,
        add_special_tokens=add_special_tokens,
    )

    input_ids = encoded["input_ids"]

    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()

    if input_ids and isinstance(input_ids[0], (list, tuple)):
        input_ids = input_ids[0]

    if not input_ids:
        raise RuntimeError(
            f"Empty tokenized prompt for job {job['job_id']}"
        )

    return {
        "prompt_token_ids": [int(token) for token in input_ids]
    }


def make_sampling_params(job, generation_config):
    do_sample = bool(
        generation_config.get("do_sample", True)
    )

    temperature = (
        float(generation_config.get("temperature", 0.7))
        if do_sample else 0.0
    )

    return SamplingParams(
        n=1,
        temperature=temperature,
        top_p=float(generation_config.get("top_p", 0.95)),
        max_tokens=int(
            generation_config.get("max_new_tokens", 128)
        ),
        repetition_penalty=float(
            generation_config.get("repetition_penalty", 1.0)
        ),
        seed=int(job["seed"]),
        skip_special_tokens=True,
    )


def run_experiment(
    item,
    llm,
    tokenizer,
    batch_size,
    debug=False,
):
    name = item["name"]
    config = item["config"]
    pending_jobs = item["pending_jobs"]
    output_path = item["output_path"]

    print("\n" + "=" * 70)
    print("EXPERIMENT:", name)
    print("=" * 70)
    print("Config:", item["config_path"].name)
    print("Manifest:", item["manifest_path"])
    print("Total selected jobs:", len(item["jobs"]))
    print("Already completed:", item["completed_count"])
    print("Pending jobs:", len(pending_jobs))
    print("Output:", output_path)

    if not pending_jobs:
        print("All jobs for this experiment are already complete.")
        return 0

    generation_config = config["generation"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_batches = math.ceil(len(pending_jobs) / batch_size)
    started = time.perf_counter()
    written = 0

    for batch_start in range(0, len(pending_jobs), batch_size):
        batch_jobs = pending_jobs[
            batch_start:batch_start + batch_size
        ]

        batch_number = batch_start // batch_size + 1

        prompts = [
            prepare_prompt(tokenizer, job)
            for job in batch_jobs
        ]

        sampling_params = [
            make_sampling_params(job, generation_config)
            for job in batch_jobs
        ]

        print(
            f"\n[{name}] Batch {batch_number}/{total_batches} "
            f"| jobs={len(batch_jobs)}"
        )

        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            use_tqdm=False,
        )

        if len(outputs) != len(batch_jobs):
            raise RuntimeError(
                "vLLM returned a different number of outputs "
                "than submitted prompts."
            )

        for job, result in zip(batch_jobs, outputs):
            raw_output = (
                result.outputs[0].text
                if result.outputs else ""
            )

            record = make_record(
                job=job,
                raw_output=raw_output,
                backend=f"{config['model']['model_id']} | vLLM {vllm.__version__}",
            )

            if result.outputs:
                record["generated_tokens"] = len(
                    result.outputs[0].token_ids
                )
                record["finish_reason"] = (
                    result.outputs[0].finish_reason
                )

            record["sampling_parameters"] = {
                "temperature": (
                    float(generation_config.get("temperature", 0.7))
                    if generation_config.get("do_sample", True)
                    else 0.0
                ),
                "top_p": float(
                    generation_config.get("top_p", 0.95)
                ),
                "max_new_tokens": int(
                    generation_config.get("max_new_tokens", 128)
                ),
                "repetition_penalty": float(
                    generation_config.get("repetition_penalty", 1.0)
                ),
                "seed": int(job["seed"]),
                "do_sample": bool(
                    generation_config.get("do_sample", True)
                ),
            }

            append_jsonl(output_path, record)
            written += 1

            print(
                f"{job['job_id']} | "
                f"valid={record['valid']} | "
                f"SMILES={record['smiles'] or '<invalid>'}"
            )

            if debug:
                print("Raw output:", repr(raw_output))

    elapsed = time.perf_counter() - started

    print(f"\nExperiment {name} finished.")
    print("New records:", written)
    print("Elapsed seconds:", round(elapsed, 2))
    print("Output:", output_path)

    return written


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Conditional molecular generation using one shared "
            "Qwen3.8-Flash-Next vLLM engine for all experiments."
        )
    )

    parser.add_argument(
        "--config-dir",
        default=str(ROOT / "configs"),
        help="Directory containing all *_zero_shot.json configs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of manifest jobs per experiment.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and manifests without loading the model.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print raw model outputs.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")

    config_dir = Path(args.config_dir)

    if not config_dir.is_absolute():
        config_dir = ROOT / config_dir

    experiments = load_experiments(
        config_dir,
        limit=args.limit,
    )

    model_id = validate_shared_settings(experiments)

    total_jobs = sum(len(x["jobs"]) for x in experiments)
    total_pending = sum(
        len(x["pending_jobs"]) for x in experiments
    )

    print("\n" + "=" * 70)
    print("CONDITIONAL MOLECULAR GENERATION")
    print("=" * 70)
    print("Experiments:", len(experiments))
    print("Model:", model_id)
    print("Total selected jobs:", total_jobs)
    print("Pending jobs:", total_pending)
    print("Completed jobs:", total_jobs - total_pending)

    for item in experiments:
        print(
            f"  {item['name']}: "
            f"{len(item['jobs'])} jobs | "
            f"{len(item['pending_jobs'])} pending"
        )

    if args.dry_run:
        print("\nDry run passed. The model was NOT loaded.")
        return

    if total_pending == 0:
        print("\nAll selected jobs are already complete.")
        return

    reference_config = experiments[0]["config"]
    engine_config = reference_config["vllm"]

    batch_size = int(engine_config.get("batch_size", 4))

    # ---------------------------------------------------------
    # CRITICAL: Load the model exactly once for all experiments.
    # ---------------------------------------------------------
    llm, tokenizer = load_engine(
        reference_config,
        model_id,
    )

    print("\nShared engine will now process all experiments.")
    print("Model reloads during this run: 0")

    total_written = 0
    run_started = time.perf_counter()

    for item in experiments:
        total_written += run_experiment(
            item=item,
            llm=llm,
            tokenizer=tokenizer,
            batch_size=batch_size,
            debug=args.debug,
        )

    total_elapsed = time.perf_counter() - run_started

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS FINISHED")
    print("=" * 70)
    print("Experiments processed:", len(experiments))
    print("New records generated:", total_written)
    print("Elapsed seconds:", round(total_elapsed, 2))
    print("Model initializations: 1")

    for item in experiments:
        print(
            f"{item['name']}: {item['output_path']}"
        )

    print("\nThe shared vLLM engine will be released when the process exits.")


if __name__ == "__main__":
    main()