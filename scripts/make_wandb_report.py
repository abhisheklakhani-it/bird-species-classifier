"""Create the W&B report for the project (curves of both final runs + the sweep).

uv run --with wandb-workspaces python scripts/make_wandb_report.py
"""

import json
from pathlib import Path

import wandb
import wandb_workspaces.reports.v2 as wr

PROJECT = "bird-species-classifier"
ROOT = Path(__file__).resolve().parents[1]

entity = wandb.Api().default_entity
cmp = {m["framework"]: m for m in json.loads((ROOT / "results/comparison.json").read_text())["models"]}
ana = json.loads((ROOT / "results/analysis.json").read_text())
sweep = json.loads((ROOT / "artifacts/sweep_best.json").read_text())
k, t = cmp["keras"], cmp["pytorch"]
lat = ana["latency_batch1_cpu"]

final_runs = wr.Runset(entity=entity, project=PROJECT, name="Final runs", filters="JobType = 'train'")
sweep_runs = wr.Runset(entity=entity, project=PROJECT, name="Sweep trials", filters="JobType = 'sweep'")

report = wr.Report(
    entity=entity,
    project=PROJECT,
    title="Bird species classifier: Keras vs PyTorch on 50 European species",
    description="EfficientNetV2-B0 (Keras) vs ConvNeXt-Tiny (PyTorch), a W&B sweep, and Grad-CAM.",
    blocks=[
        wr.H1("Result"),
        wr.MarkdownBlock(
            "Same leakage-free split (6,453 train / 1,000 val / 1,000 test, 20 per species), same 10-epoch "
            "budget and the same metric code for both frameworks.\n\n"
            "| | Keras EfficientNetV2-B0 | PyTorch ConvNeXt-Tiny |\n|---|---|---|\n"
            f"| Test accuracy | {k['test_accuracy']:.1%} | **{t['test_accuracy']:.1%}** |\n"
            f"| Test macro-F1 | {k['test_macro_f1']:.3f} | **{t['test_macro_f1']:.3f}** |\n"
            f"| Parameters | **{k['params_m']:.1f} M** | {t['params_m']:.1f} M |\n"
            f"| Training time (T4) | {k['train_seconds']:.0f} s | **{t['train_seconds']:.0f} s** |\n"
            f"| CPU latency, batch 1 (M2) | **{lat['keras_tf_function_ms']:.0f} ms** (tf.function) "
            f"| {lat['convnext_onnxruntime_ms']:.0f} ms (ONNX Runtime) |\n\n"
            f"McNemar's exact test on the same test images: ConvNeXt alone right on "
            f"{ana['mcnemar']['only_b_right']}, Keras alone on {ana['mcnemar']['only_a_right']}, "
            f"p = {ana['mcnemar']['p_value']:.4f}."
        ),
        wr.H1("Training curves of the two final runs"),
        wr.PanelGrid(
            runsets=[final_runs],
            panels=[
                wr.LinePlot(
                    title="Validation accuracy per epoch", x="_step", y=["val/accuracy", "epoch/val_accuracy"]
                ),
                wr.LinePlot(title="Training loss per epoch", x="_step", y=["train/loss", "epoch/loss"]),
            ],
        ),
        wr.H1("Sweep: learning rate and augmentation (ConvNeXt, 5 epochs, validation only)"),
        wr.MarkdownBlock(
            f"8 Bayesian trials. All light-augmentation trials between 6e-5 and 2e-4 reached "
            f"98.4-98.5 % validation accuracy: on this clean, tightly cropped data the learning rate "
            f"barely matters in that range, and strong augmentation is slightly worse. Best: "
            f"lr {sweep['lr']:.2e}, '{sweep['aug']}'. The test split was never used here."
        ),
        wr.PanelGrid(
            runsets=[sweep_runs],
            panels=[
                wr.ParallelCoordinatesPlot(
                    columns=[
                        wr.ParallelCoordinatesPlotColumn("c::lr"),
                        wr.ParallelCoordinatesPlotColumn("c::aug"),
                        wr.ParallelCoordinatesPlotColumn("summary:best_val/accuracy"),
                    ]
                ),
                wr.ScatterPlot(
                    title="Validation accuracy vs learning rate",
                    x="c::lr",
                    y="summary:best_val/accuracy",
                    log_x=True,
                ),
            ],
        ),
        wr.P(
            "Code: https://github.com/abhisheklakhani-it/bird-species-classifier · "
            "Demo: https://huggingface.co/spaces/lakhaniabhi/european-bird-classifier"
        ),
    ],
)
report.save()

# Reports are only viewable by others when the project itself is public
# ("USER_READ" = anyone can view). Uses wandb's own project-upsert mutation.
from wandb.apis._generated import CREATE_PROJECT_GQL, UpsertModelInput  # noqa: E402

try:
    res = wandb.Api()._service_api.execute_graphql(
        CREATE_PROJECT_GQL,
        {"input": UpsertModelInput(name=PROJECT, entity_name=entity, access="USER_READ").model_dump()},
    )
    res = res.get("data", res)["result"]
    print("project access:", (res["model"] or res["project"])["access"])
except Exception as e:  # visibility can also be set in the UI: project -> Overview -> Edit
    print("project access: could not set automatically:", type(e).__name__, str(e)[:200])
print(report.url)
