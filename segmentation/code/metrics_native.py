"""Subject-level segmentation metrics on each physician-confirmed native ROI."""
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def evaluate(cases, prediction_dir, release, destination):
    release = Path(release); prediction_dir = Path(prediction_dir); destination = Path(destination)
    records = []
    metadata = {r["Case_ID"]: r for r in json.loads((release / "release.json").read_text())["cases"]}
    neighborhood = generate_binary_structure(3, 1)
    for cid in cases:
        ref_image = sitk.ReadImage(str(release / "labels" / f"{cid}.nii.gz"))
        pred_image = sitk.ReadImage(str(prediction_dir / f"{cid}.nii.gz"))
        assert pred_image.GetSize() == ref_image.GetSize()
        for getter in ("GetOrigin", "GetSpacing", "GetDirection"):
            assert np.allclose(getattr(pred_image,getter)(), getattr(ref_image,getter)(), atol=1e-4, rtol=0), cid
        ref = sitk.GetArrayFromImage(ref_image); pred = sitk.GetArrayFromImage(pred_image)
        spacing = np.asarray(ref_image.GetSpacing())[::-1]
        voxel_ml = float(np.prod(spacing))/1000
        for code, tissue in enumerate(["IMAT", "SAT", "muscle", "bone"], 1):
            a = ref == code; b = pred == code
            na, nb = int(a.sum()), int(b.sum()); tp = int((a & b).sum())
            row = dict(Case_ID=cid, source=metadata[cid]["source"], group=metadata[cid]["group"], tissue=tissue,
                reference_voxels=na, prediction_voxels=nb,
                dice=2*tp/(na+nb) if na+nb else None,
                precision=tp/nb if nb else (1.0 if not na else 0.0),
                recall=tp/na if na else None,
                reference_volume_ml=na*voxel_ml, prediction_volume_ml=nb*voxel_ml,
                volume_bias_ml=(nb-na)*voxel_ml, relative_volume_bias=(nb-na)/na if na else None,
                imat_as_sat_voxels=int(((ref==1)&(pred==2)).sum()) if code==1 else None,
                sat_as_imat_voxels=int(((ref==2)&(pred==1)).sum()) if code==1 else None,
                imat_as_sat_fraction=float(((ref==1)&(pred==2)).sum()/(ref==1).sum()) if code==1 and (ref==1).any() else None,
                sat_as_imat_fraction=float(((ref==2)&(pred==1)).sum()/(ref==2).sum()) if code==1 and (ref==2).any() else None,
                hd95_mm=None, assd_mm=None, surface_status="empty_mask" if not na or not nb else "available")
            if na and nb:
                sa = a & ~binary_erosion(a, structure=neighborhood, border_value=0)
                sb = b & ~binary_erosion(b, structure=neighborhood, border_value=0)
                ab = distance_transform_edt(~sb, sampling=spacing)[sa]
                ba = distance_transform_edt(~sa, sampling=spacing)[sb]
                distances = np.concatenate([ab, ba])
                row["hd95_mm"] = float(np.percentile(distances, 95))
                row["assd_mm"] = float(distances.mean())
            records.append(row)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_subject_tissue.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    subject_rows = []
    for cid in cases:
        tissues = {r["tissue"]:r for r in records if r["Case_ID"]==cid}
        valid = [r["dice"] for r in tissues.values() if r["dice"] is not None]
        subject_rows.append(dict(Case_ID=cid, Subject_ID=metadata[cid]["Subject_ID"], source=metadata[cid]["source"],
            group=metadata[cid]["group"], IMAT_Dice=tissues["IMAT"]["dice"], SAT_Dice=tissues["SAT"]["dice"],
            muscle_Dice=tissues["muscle"]["dice"], bone_Dice=tissues["bone"]["dice"],
            macro_Dice=float(np.mean(valid)) if valid else None, evaluable_tissues=len(valid)))
    with (destination / "per_subject.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(subject_rows[0])); writer.writeheader(); writer.writerows(subject_rows)
    summary = {}
    for source in sorted({r["source"] for r in records}):
        summary[source] = {}
        for tissue in ["IMAT", "SAT", "muscle", "bone"]:
            relevant = [r for r in records if r["source"]==source and r["tissue"]==tissue]
            valid = [r["dice"] for r in relevant if r["dice"] is not None]
            summary[source][tissue] = dict(n=len(relevant), evaluable=len(valid),
                both_empty=len(relevant)-len(valid), mean_dice=float(np.mean(valid)) if valid else None,
                surface_failures=sum(r["surface_status"]!="available" for r in relevant))
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
