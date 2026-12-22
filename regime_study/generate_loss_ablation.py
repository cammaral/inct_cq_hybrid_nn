from pathlib import Path
import yaml

REGIMES = ["R1", "R2", "R3", "R4"]
MODELS = ["mlp", "qpinn"]
SEEDS = [1924, 1925, 1926]

WEIGHTS = {
    "W01": (1, 1, 1),
    "W02": (1, 2, 2),
    "W03": (1, 5, 5),
    "W04": (1, 10, 10),
    "W05": (1, 20, 20),
    "W06": (2, 1, 1),
    "W07": (5, 1, 1),
    "W08": (10, 1, 1),
    "W09": (1, 5, 1),
    "W10": (1, 10, 1),
    "W11": (1, 1, 5),
    "W12": (1, 1, 10),
    "W13": (1, 10, 5),
    "W14": (1, 5, 10),
}

CONFIG_ROOT = Path("configs/loss_ablation_3seeds")
RESULT_ROOT = Path("results/loss_ablation_3seeds")


def main():

    count = 0

    for weight_id, weights in WEIGHTS.items():

        for regime in REGIMES:

            for model in MODELS:

                source = Path(
                    f"configs/regimes/{regime}/{model}.yaml"
                )

                cfg = yaml.safe_load(source.read_text())

                pde, ic, bc = weights

                cfg["training"]["lambda_pde"] = float(pde)
                cfg["training"]["lambda_ic"] = float(ic)
                cfg["training"]["lambda_bc"] = float(bc)

                cfg["seeds"] = SEEDS.copy()

                cfg["output"] = str(
                    RESULT_ROOT / weight_id / regime / model
                )

                assert cfg["training"]["epochs"] == 15000
                assert cfg["data"]["n_f"] == 2000
                assert cfg["data"]["n_ic"] == 200
                assert cfg["data"]["n_bc"] == 200

                assert cfg["model"]["depth"] == 4
                assert cfg["model"]["width"] == 32

                if model == "qpinn":

                    assert cfg["model"]["n_qubits"] == 8
                    assert cfg["model"]["n_layers"] == 6
                    assert cfg["model"]["degree"] == 3
                    assert cfg["model"]["lambda_inf"] == 0.0
                    assert not cfg["model"]["trainable_obs_scale"]
                    assert cfg["expected_params"] == 3393

                else:

                    assert cfg["expected_params"] == 3297

                destination = (
                    CONFIG_ROOT
                    / weight_id
                    / regime
                    / f"{model}.yaml"
                )

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                destination.write_text(
                    yaml.safe_dump(cfg, sort_keys=False)
                )

                count += 1

    print(f"Configurations generated: {count}")
    print(f"Total experiments: {count * len(SEEDS)}")


if __name__ == "__main__":
    main()
