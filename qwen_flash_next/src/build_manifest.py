import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_PROPERTIES = {"logp", "tpsa", "sas", "qed"}


def load_config(path):
    path = Path(path)

    if not path.is_absolute() and not path.exists():
        path = ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f), path


def normalize_targets(properties, fixed_targets):
    targets = []

    for item in fixed_targets:
        if len(properties) == 1:
            if isinstance(item, dict):
                raise ValueError("Single-property targets must be numeric.")

            targets.append({properties[0]: float(item)})

        else:
            if not isinstance(item, dict):
                raise ValueError("Multi-property targets must be dictionaries.")

            if set(item) != set(properties):
                raise ValueError(
                    f"Target properties mismatch. Expected {properties}, "
                    f"received {list(item)}"
                )

            targets.append({
                prop: float(item[prop])
                for prop in properties
            })

    return targets


def atomic_write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(path)


def build_manifest(config, config_path):
    experiments = config["experiments"]

    if len(experiments) != 1:
        raise ValueError("Each config must contain exactly one experiment.")

    experiment, properties = next(iter(experiments.items()))

    unknown = set(properties) - SUPPORTED_PROPERTIES
    if unknown:
        raise ValueError(f"Unsupported properties: {sorted(unknown)}")

    fixed_targets = (
        config.get("targets", {})
        .get("fixed_targets", {})
        .get(experiment)
    )

    if fixed_targets is None:
        raise ValueError(f"No fixed targets configured for {experiment}.")

    targets = normalize_targets(properties, fixed_targets)

    expected_targets = int(config["targets"]["targets_per_experiment"])

    if len(targets) != expected_targets:
        raise ValueError(
            f"Expected {expected_targets} targets, received {len(targets)}."
        )

    generation = config["generation"]
    counts = generation["generations_per_replicate_by_target"]

    if len(counts) != len(targets):
        raise ValueError(
            "Generation counts must contain exactly one entry per target."
        )

    counts = [int(value) for value in counts]

    if any(value <= 0 for value in counts):
        raise ValueError("Generation counts must all be positive.")

    replicates = int(generation.get("replicates_per_target", 1))

    if replicates < 1:
        raise ValueError("replicates_per_target must be positive.")

    total_jobs = sum(counts) * replicates

    if total_jobs != 1000:
        raise ValueError(
            f"{experiment}: expected 1,000 jobs, configured {total_jobs}."
        )

    base_seed = int(config["seed"])
    seed_offset = int(config.get("target_seed_offset", 0))

    target_manifest = {
        "project": config["project"],
        "experiment_name": config["experiment_name"],
        "model": config["model"]["model_id"],
        "generation_type": "conditional_zero_shot",
        "source_split": "fixed_reference_targets",
        "config": str(config_path),
        "seed": base_seed,
        "target_seed_offset": seed_offset,
        "properties": properties,
        "number_of_targets": len(targets),
        "generations_per_experiment": total_jobs,
        "targets": [],
    }

    jobs = []
    job_index = 0

    for target_index, (target_values, samples) in enumerate(
        zip(targets, counts)
    ):
        target_id = f"{experiment}_target_{target_index + 1}"

        target_manifest["targets"].append({
            "target_id": target_id,
            "target_index": target_index,
            "properties": properties,
            "targets": target_values,
            "generations": samples * replicates,
        })

        for replicate in range(replicates):
            for sample in range(samples):
                job_seed = (
                    base_seed
                    + seed_offset * 1_000_000
                    + target_index * 100_000
                    + replicate * 1_000
                    + sample
                )

                jobs.append({
                    "job_index": job_index,
                    "job_id": (
                        f"{experiment}"
                        f"__t{target_index:02d}"
                        f"__r{replicate:02d}"
                        f"__s{sample:04d}"
                    ),
                    "experiment": experiment,
                    "properties": properties,
                    "target_id": target_id,
                    "target_index": target_index,
                    "targets": target_values,
                    "replicate_index": replicate,
                    "sample_index": sample,
                    "seed": job_seed,
                })

                job_index += 1

    paths = config["paths"]

    target_path = ROOT / paths["target_manifest"]
    jobs_path = ROOT / paths["job_manifest"]

    atomic_write_json(target_path, target_manifest)
    atomic_write_jsonl(jobs_path, jobs)

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment}")
    print("=" * 60)
    print("Model:", config["model"]["model_id"])
    print("Properties:", properties)
    print("Targets:", len(targets))
    print("Generations:", len(jobs))
    print("Target manifest:", target_path)
    print("Job manifest:", jobs_path)
    print("Validation: PASSED")


def main():
    parser = argparse.ArgumentParser(
        description="Build fixed-target conditional generation manifests."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    build_manifest(config, config_path)


if __name__ == "__main__":
    main()