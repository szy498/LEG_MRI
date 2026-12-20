# TransUNet-DFA segmentation

The segmentation model uses aligned Water, Fat and fat-fraction (FF) volumes
of the bilateral mid-thigh. The local acquisition ROI spans 29 slices at
3 mm per slice (87 mm). The two decoders predict tissues and an auxiliary
superficial/deep partition. See `config/groups.json` for the primary model
and comparison configurations.

## Inference on a prepared ROI

Install PyTorch for your device, then install the segmentation dependencies in
a dedicated environment.

```bash
python -m pip install nnunetv2==2.8.1 dynamic-network-architectures==0.4.4 ml-collections==1.1.0
python segmentation/code/predict.py --model /path/to/model --input /path/to/rois --output /path/to/masks --device cuda
```

The model directory must contain an inference checkpoint named
`checkpoint_final.pth` with `network_weights` and
`inference_allowed_mirroring_axes`, plus its matching `plans.json` and
`dataset.json`. For each aligned ROI, name the channels
`<id>_0000.nii.gz` (Water), `<id>_0001.nii.gz` (Fat) and
`<id>_0002.nii.gz` (FF). The predictor applies the model's configured
preprocessing and returns a mask on the input grid. Labels are 0 background,
1 IMAT, 2 subcutaneous fat, 3 skeletal muscle and 4 bone.

## Training source

`code/formal_trainer.py` and `code/nnUNetTrainerIMAT15.py` define the nnU-Net
trainers. The primary trainer is `nnUNetTrainerFormalTransDFA` with
`config/Formal7.json`. Register the base trainer and the formal trainer in
your isolated nnU-Net environment, and make this repository's
`segmentation/code` importable there. For Transformer initialization during
training, set `LEG_MRI_TRANSUNET_PRETRAINED` to the upstream
`R50+ViT-B_16.npz` file. Training requires local masks, preprocessing and
subject partitions. For the official 3D TransUNet comparison, install
`fvcore` as well.
