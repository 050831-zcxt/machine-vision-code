from pathlib import Path
import csv
import gc
import time

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore


PROJECT_ROOT = Path(r"D:\mvtec_patchcore")
CATEGORY = "bottle"

DATASET_ROOT = PROJECT_ROOT / "datasets" / "MVTecAD"
RESULTS_ROOT = PROJECT_ROOT / "results_ablation"

EXPERIMENTS = [
    {
        "name": "baseline_layer2_layer3",
        "backbone": "wide_resnet50_2",
        "layers": ("layer2", "layer3"),
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
    },
    {
        "name": "optim_multiscale_layer1_layer2_layer3",
        "backbone": "wide_resnet50_2",
        "layers": ("layer1", "layer2", "layer3"),
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
    },
    {
        "name": "optim_texture_layer1_layer2",
        "backbone": "wide_resnet50_2",
        "layers": ("layer1", "layer2"),
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
    },
    {
        "name": "optim_multiscale_dense_memory",
        "backbone": "wide_resnet50_2",
        "layers": ("layer1", "layer2", "layer3"),
        "coreset_sampling_ratio": 0.2,
        "num_neighbors": 9,
    },
]


def to_float(value):
    try:
        return float(value)
    except Exception:
        try:
            return float(value.item())
        except Exception:
            return value


def run_one_experiment(cfg):
    print("\n" + "=" * 80)
    print(f"Running experiment: {cfg['name']}")
    print("=" * 80)

    datamodule = MVTecAD(
        root=DATASET_ROOT,
        category=CATEGORY,
        train_batch_size=4,
        eval_batch_size=4,
        num_workers=0,
    )

    model = Patchcore(
        backbone=cfg["backbone"],
        layers=cfg["layers"],
        pre_trained=True,
        coreset_sampling_ratio=cfg["coreset_sampling_ratio"],
        num_neighbors=cfg["num_neighbors"],
    )

    engine = Engine(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        default_root_dir=RESULTS_ROOT / cfg["name"],
    )

    start_time = time.time()

    engine.fit(model=model, datamodule=datamodule)
    test_results = engine.test(model=model, datamodule=datamodule)

    elapsed_time = time.time() - start_time

    metrics = test_results[0] if isinstance(test_results, list) else test_results

    row = {
        "experiment": cfg["name"],
        "category": CATEGORY,
        "backbone": cfg["backbone"],
        "layers": "+".join(cfg["layers"]),
        "coreset_sampling_ratio": cfg["coreset_sampling_ratio"],
        "num_neighbors": cfg["num_neighbors"],
        "elapsed_seconds": round(elapsed_time, 2),
    }

    for key, value in metrics.items():
        row[key] = to_float(value)

    print("\nExperiment result:")
    for key, value in row.items():
        print(f"{key}: {value}")

    gc.collect()

    return row


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    all_results = []

    for cfg in EXPERIMENTS:
        try:
            result = run_one_experiment(cfg)
            all_results.append(result)
        except Exception as e:
            print(f"\nExperiment failed: {cfg['name']}")
            print(e)

    csv_path = RESULTS_ROOT / "bottle_patchcore_ablation_results.csv"

    if all_results:
        fieldnames = sorted(set().union(*(row.keys() for row in all_results)))

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        print("\n" + "=" * 80)
        print(f"All results saved to: {csv_path}")
        print("=" * 80)


if __name__ == "__main__":
    main()