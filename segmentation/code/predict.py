"""Segment aligned Water, Fat and FF thigh MRI ROIs with TransUNet-DFA."""

import argparse
import json
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from formal_networks import build_dfa


def load_model(model_dir):
    plans = PlansManager(json.loads((model_dir / "plans.json").read_text(encoding="utf-8")))
    dataset = json.loads((model_dir / "dataset.json").read_text(encoding="utf-8"))
    configuration = plans.get_configuration("3d_fullres")
    labels = plans.get_label_manager(dataset)
    network = build_dfa(
        configuration,
        channels=len(dataset["channel_names"]),
        classes=labels.num_segmentation_heads,
        deep_supervision=False,
        pretrained=False,
    )
    checkpoint = torch.load(
        model_dir / "checkpoint_final.pth", map_location="cpu", weights_only=True
    )
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    network.eval()
    return network, plans, configuration, dataset, checkpoint["inference_allowed_mirroring_axes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    network, plans, configuration, dataset, axes = load_model(args.model)
    device = torch.device(args.device)
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=device.type == "cuda",
        device=device,
    )
    predictor.manual_initialization(
        network,
        plans,
        configuration,
        [network.state_dict()],
        dataset,
        "nnUNetTrainerFormalTransDFA",
        axes,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    predictor.predict_from_files(
        str(args.input), str(args.output),
        num_processes_preprocessing=args.workers,
        num_processes_segmentation_export=args.workers,
    )


if __name__ == "__main__":
    main()
