import os
import random
import sys
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from pathlib import Path
from scipy.ndimage import label
import monai
import gc
from multiprocessing import get_context
import multiprocessing as mp
import SimpleITK as sitk
import copy
import math
import argparse
from monai.metrics import DiceMetric, SurfaceDiceMetric, compute_surface_dice
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

matplotlib.use("Agg")

if torch.cuda.get_device_properties(0).major >= 8:
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


from sam2.build_sam import build_sam2_video_predictor


def show_mask_2D(mask_2D, ax, color='red'):
    mask_2D_overlay = np.zeros((*mask_2D.shape, 4))
    mask_2D_overlay[mask_2D == 1] = np.array([1, 0, 0, 0.15]) if color == 'red' else np.array([0, 1, 0, 0.3])
    ax.imshow(mask_2D_overlay)



def calc_metrics(mask_2D, predicted_mask_2D, spacing_y, spacing_x):

    tp = np.sum((mask_2D == 1) & (predicted_mask_2D == 1))
    fp = np.sum((mask_2D == 0) & (predicted_mask_2D == 1))
    tn = np.sum((mask_2D == 0) & (predicted_mask_2D == 0))
    fn = np.sum((mask_2D == 1) & (predicted_mask_2D == 0))

    # Calculate IoU
    intersection = tp
    union = tp + fp + fn
    iou = intersection / union if union != 0 else np.nan

    dice = 2 * tp / (2 * tp + fp + fn)

    # Calculate Precision
    precision = tp / (tp + fp) if (tp + fp) != 0 else np.nan

    # Calculate Recall
    recall = tp / (tp + fn) if (tp + fn) != 0 else np.nan

    label_mask_2D_tensor = torch.tensor(mask_2D).unsqueeze(0).unsqueeze(0)
    pred_mask_2D_tensor = torch.tensor(predicted_mask_2D).unsqueeze(0).unsqueeze(0)

    hd_95 = float(monai.metrics.compute_hausdorff_distance(pred_mask_2D_tensor, label_mask_2D_tensor, percentile=95, spacing=(spacing_y, spacing_x)))

    tolerance_1mm = [1.0]  # Tolerance of 1 mm
    tolerance_3mm = [3.0]  # Tolerance of 3 mm

    # Compute NSD for 1 mm tolerance globally across the whole 3D scan
    nsd_1mm = compute_surface_dice(
        y_pred=pred_mask_2D_tensor,
        y=label_mask_2D_tensor,
        class_thresholds=tolerance_1mm,
        spacing=(spacing_y, spacing_x),
        include_background=False
    ).item()

    # Compute NSD for 3 mm tolerance globally across the whole 3D scan
    nsd_3mm = compute_surface_dice(
        y_pred=pred_mask_2D_tensor,
        y=label_mask_2D_tensor,
        class_thresholds=tolerance_3mm,
        spacing=(spacing_y, spacing_x),
        include_background=False
    ).item()


    if math.isnan(hd_95) and tp == 0:
        hd_95 = np.inf

    if math.isnan(hd_95):
        raise ValueError("Hausdorff distance (hd_95) is NaN.")
    if math.isnan(iou):
        raise ValueError("IoU is NaN.")
    if np.sum((mask_2D == 1)) == 0:
        raise ValueError("Mask has no positive pixels.")


    return tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm


def create_comparison_plot(image_2D, mask_2D_predicted, mask_2D, iou, dice, precision, recall, nsd_1mm, vis_path, out_frame_idx, label_id):
    # Create a figure with 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # Original image_2D
    axes[0].imshow(image_2D, cmap='gray')
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    # Image with overlay predicted mask_2D
    axes[1].imshow(image_2D, cmap='gray')
    show_mask_2D(mask_2D_predicted, axes[1], color='red')
    axes[1].set_title(f"Image with Predicted Mask for label id {label_id}")
    axes[1].axis('off')

    # Image with overlay true mask_2D
    axes[2].imshow(image_2D, cmap='gray')
    show_mask_2D(mask_2D, axes[2], color='green')
    axes[2].set_title(f"Image with True Mask for label id {label_id}")
    axes[2].axis('off')

    # Image with overlay both mask_2Ds
    axes[3].imshow(image_2D, cmap='gray')
    show_mask_2D(mask_2D_predicted, axes[3], color='red')
    show_mask_2D(mask_2D, axes[3], color='green')
    axes[3].set_title(f"Image with Predicted and True Mask for label id {label_id}")
    axes[3].axis('off')

    # Add text below the panels with IoU, precision, and recall
    plt.figtext(0.5, 0.01, f"DCE: {dice:.4f}, IoU: {iou:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, 'NSD 1mm': {nsd_1mm:.4f}", ha="center", fontsize=12)

    plt.savefig(os.path.join(vis_path, f"mask_2D_comparison_label_id_{label_id}_frame_{out_frame_idx}.png"))
    plt.close(fig)
    plt.close('all')

def jitter_box(center, spacing_x, spacing_y, width, height, rng=None,
               abs_size_jitter_mm=2.0, abs_trans_mm=1.0,
               frac_size=0.05, frac_trans=0.05):
    """
    Jitter a bounding box with size and translation perturbations.

    Parameters
    ----------
    center : dict
        Must contain bbox_x1, bbox_y1, bbox_x2, bbox_y2.
    spacing_x, spacing_y : float
        Pixel spacing in mm (x and y directions).
    width, height : int
        Image dimensions (for clipping).
    rng : np.random.Generator, optional
        Random number generator. If None, a default is created.
    abs_size_jitter_mm : float
        Maximum absolute size change per axis (mm).
    abs_trans_mm : float
        Maximum absolute translation per axis (mm).
    frac_size : float
        Fraction of box size used as limit for size jitter.
    frac_trans : float
        Fraction of box size used as limit for translation jitter.

    Returns
    -------
    box : np.ndarray of int32, shape (4,)
        The jittered bounding box [x1, y1, x2, y2].
    """

    if rng is None:
        rng = np.random.default_rng()

    # Current box size in mm
    w_px = center['bbox_x2'] - center['bbox_x1']
    h_px = center['bbox_y2'] - center['bbox_y1']
    w_mm = w_px * spacing_x
    h_mm = h_px * spacing_y

    # Compute max jitter limits (absolute vs fraction of size)
    max_dx_mm = min(abs_size_jitter_mm, frac_size * w_mm)
    max_dy_mm = min(abs_size_jitter_mm, frac_size * h_mm)
    max_tx_mm = min(abs_trans_mm, frac_trans * w_mm)
    max_ty_mm = min(abs_trans_mm, frac_trans * h_mm)

    # Size jitter (uniform shrink/grow)
    dx_mm = rng.uniform(-max_dx_mm, max_dx_mm)
    dy_mm = rng.uniform(-max_dy_mm, max_dy_mm)

    dx = dx_mm / spacing_x
    dy = dy_mm / spacing_y

    tx_mm = rng.uniform(-max_tx_mm, max_tx_mm)
    ty_mm = rng.uniform(-max_ty_mm, max_ty_mm)
    tx = tx_mm / spacing_x
    ty = ty_mm / spacing_y

    # Apply jitter
    x1 = int(np.rint(center['bbox_x1'] - dx/2 + tx))
    y1 = int(np.rint(center['bbox_y1'] - dy/2 + ty))
    x2 = int(np.rint(center['bbox_x2'] + dx/2 + tx))
    y2 = int(np.rint(center['bbox_y2'] + dy/2 + ty))

    # Clip to image bounds
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    # Safeguard if degenerate
    if x2 <= x1 or y2 <= y1:
        x1 = int(center['bbox_x1'])
        y1 = int(center['bbox_y1'])
        x2 = int(center['bbox_x2'])
        y2 = int(center['bbox_y2'])

    return np.array([x1, y1, x2, y2], dtype=np.int32)

def create_jittered_dot(
    entity_mask_2D: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    rng: np.random.Generator,
    max_trans_mm: float = 2.0,
    max_frac: float = 0.10,
    max_tries: int = 100,
):
    """
    From a binary mask (H, W), pick the most interior foreground pixel (via EDT)
    and jitter it. Jitter is limited to at most `max_trans_mm` OR `max_frac` of
    the object's bbox size per axis. Ensures the final (x, y) is still inside
    the foreground. Falls back to the interior point if jittering fails.

    Returns:
        points: np.ndarray shape (1, 2) -> [[x, y]] as float32
        labels: np.ndarray shape (1,)   -> [1] as int32 (positive point)
    """
    H, W = entity_mask_2D.shape
    fg = entity_mask_2D.astype(bool)
    if not fg.any():
        raise ValueError("create_jittered_dot: mask has no foreground.")

    ys, xs = np.where(fg)
    # Bbox and per-axis jitter limits (in pixels), same logic as your original
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    w_px = x_max - x_min + 1
    h_px = y_max - y_min + 1

    max_dx_px = min(max_trans_mm / spacing_x, max_frac * w_px)
    max_dy_px = min(max_trans_mm / spacing_y, max_frac * h_px)

    # Distance transform to get the maximally interior pixel as the base
    dist = distance_transform_edt(fg)
    y0, x0 = np.unravel_index(dist.argmax(), dist.shape)

    # Try jittering around the interior point (same retry behavior)
    for _ in range(max_tries):
        dx = rng.uniform(-max_dx_px, max_dx_px)
        dy = rng.uniform(-max_dy_px, max_dy_px)
        x = int(np.rint(x0 + dx))
        y = int(np.rint(y0 + dy))
        if 0 <= x < W and 0 <= y < H and fg[y, x]:
            points = np.array([[x, y]], dtype=np.float32)
            labels = np.array([1], dtype=np.int32)
            return points, labels

    # Fallback: return the interior point (guaranteed to be inside the mask)
    points = np.array([[x0, y0]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    return points, labels


def correct_large_deviation_components(
    entity_mask_2D_pred: np.ndarray,
    entity_mask_2D: np.ndarray,
    spacing_mm=(1.0, 1.0),      # (row_spacing_mm, col_spacing_mm)
    threshold_mm=1.0,           # deviation threshold in millimeters
    connectivity=2              # 1=4-connectivity, 2=8-connectivity for 2D
) -> np.ndarray:
    """
    Corrects predicted mask only for connected XOR components that contain
    pixels whose deviation from the GT exceeds 'threshold_mm'.

    FP criterion: any pixel where pred=1, gt=0 with distance_to_GT_foreground > threshold_mm.
    FN criterion: any pixel where pred=0, gt=1 with distance_to_GT_background > threshold_mm.

    Parameters
    ----------
    entity_mask_2D_pred : np.ndarray (H, W), 0/1
    entity_mask_2D      : np.ndarray (H, W), 0/1
    spacing_mm          : tuple(float, float) physical spacing per pixel (row, col) in mm
    threshold_mm        : float, millimeter threshold
    connectivity        : int, 1 for 4-connectivity, 2 for 8-connectivity

    Returns
    -------
    corrected_mask_2D : np.ndarray (H, W), dtype=uint8
    """
    pred = entity_mask_2D_pred.astype(bool)
    gt   = entity_mask_2D.astype(bool)

    # XOR error map (islands to consider)
    err = np.logical_xor(pred, gt)

    # structure defines connectivity; for 2D, 8-connectivity is a 3x3 ones kernel.
    structure = np.ones((3, 3), dtype=int) if connectivity == 2 else np.array([[0,1,0],
                                                                                [1,1,1],
                                                                                [0,1,0]], dtype=int)
    lbl, n_cc = label(err, structure=structure)

    dist_to_fg = distance_transform_edt(~gt, sampling=spacing_mm)  # non-GT -> GT
    dist_to_bg = distance_transform_edt( gt, sampling=spacing_mm)  # GT -> background

    # Masks to identify FP and FN pixels
    fp =  pred & ~gt
    fn = ~pred &  gt

    corrected = pred.copy()

    # Iterate components; correct whole component if it contains a "large" deviation
    for k in range(1, n_cc + 1):
        comp = (lbl == k)

        # Check FP criterion in this component
        has_large_fp = False
        comp_fp = comp & fp
        if comp_fp.any():
            if np.any(dist_to_fg[comp_fp] > threshold_mm):
                has_large_fp = True

        # Check FN criterion in this component
        has_large_fn = False
        comp_fn = comp & fn
        if comp_fn.any():
            if np.any(dist_to_bg[comp_fn] > threshold_mm):
                has_large_fn = True

        if has_large_fp or has_large_fn:
            # Overwrite pred with GT only inside this component
            corrected[comp] = gt[comp]

    return corrected.astype(np.uint8)


def process(model_type, dataset_path, patient, dice_thresh, nsd_1mm_thresh, prompt, corr):


    print(f"processing {patient} dice_thresh {dice_thresh} nsd_1mm_thresh {nsd_1mm_thresh} prompt {prompt} corr {corr}")

    script_dir = Path(__file__).resolve().parent

    if model_type == 'sam2_hiera_tiny':
        sam2_checkpoint = script_dir.parent / "checkpoints" / "sam2_hiera_tiny.pt" # see download_ckpts.sh in checkpoits folder
        model_type_desc = 'tiny'
    model_cfg = "sam2_hiera_t.yaml"
    

    images_3D_path = dataset_path / f"SAM_2_annotation_simulation/imagesTr/{patient}"
    masks_3D_path = dataset_path / "SAM_2_annotation_simulation/labelsTr_cls_1/"

    labeled_masks_3D_path = dataset_path / "SAM_2_annotation_simulation/labeled_labelsTr/"
    vis_path = dataset_path / f"SAM_2_annotation_simulation/{model_type_desc}_vis/{patient}_dice_thresh_{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}_corr_{corr}"
    masks_3D_pred_path = dataset_path / f"SAM_2_annotation_simulation/{model_type_desc}_predictionsTr/dice_thresh_{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}_corr_{corr}"
    entity_masks_3D_pred_path = dataset_path / f"SAM_2_annotation_simulation/{model_type_desc}_entity_predictionsTr/dice_thresh_{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}_corr_{corr}"

    mask_3D_annotation_simulation_path = dataset_path / f"SAM_2_annotation_simulation/{model_type_desc}_ann_sim_labelsTr/dice_thresh_{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}_corr_{corr}"
    
    final_out_file = mask_3D_annotation_simulation_path / f"{patient}.nii.gz"

    # --- Skip if already done ---
    if final_out_file.exists():
        print(f"Skipping {patient} (already exists: {final_out_file})")
        return None
    
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)

        coordinates_center = pd.read_csv(images_3D_path / 'coordinates_center.csv')

        mask_3D_sitk = sitk.ReadImage(Path(masks_3D_path) / (patient + ".nii.gz"))
        mask_3D = sitk.GetArrayFromImage(mask_3D_sitk)

        mask_3D_pred = np.zeros_like(mask_3D, dtype=bool)
        mask_3D_annotation_simulation = np.zeros_like(mask_3D, dtype=bool)

        height, width = mask_3D.shape[1:]

        spacing_x, spacing_y, spacing_z = mask_3D_sitk.GetSpacing()


        if 1 not in mask_3D: # if class 1 is not in mask, do not segment
            torch.cuda.empty_cache()
            return {'patient': patient, 'warning': 'no class 1 in label mask volume'}
        labeled_mask_3D_sitk = sitk.ReadImage(Path(labeled_masks_3D_path) / (f'{patient}_cls_1' + ".nii.gz"))
        labeled_mask_3D = sitk.GetArrayFromImage(labeled_mask_3D_sitk)

        # scan all the JPEG frame names in this directory
        frame_names = [
            p for p in os.listdir(images_3D_path)
            if os.path.splitext(p)[-1] in [".png"]
        ]
        frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

        Path(vis_path).mkdir(parents=True, exist_ok=True)
        Path(masks_3D_pred_path).mkdir(parents=True, exist_ok=True)
        Path(entity_masks_3D_pred_path).mkdir(parents=True, exist_ok=True)
        Path(mask_3D_annotation_simulation_path).mkdir(parents=True, exist_ok=True)

        inference_state = predictor.init_state(video_path=str(images_3D_path))

        stats = []

        ##############
        ## initial prompt in the center slice
        centers = coordinates_center[coordinates_center['class'] == 1]
        for index_center, center in centers.iterrows():

            predictor.reset_state(inference_state)
            
            center_z = center['center_z']

            entity_mask_3D_pred = np.zeros_like(mask_3D)
            
            # mask of one entity, e.g. one tumor
            entity_mask_3D = np.where(labeled_mask_3D == center['label_id'], 1, 0)
            entity_mask_3D_annotation_simulation = copy.deepcopy(entity_mask_3D)

            entity_mask_2D = np.where(labeled_mask_3D[center_z,:,:] == center['label_id'], 1, 0).astype('uint8')

            z_indices, y_indices, x_indices = np.where(labeled_mask_3D == center['label_id'])
            z_min_obj, z_max_obj = np.min(z_indices), np.max(z_indices)
            num_z_steps_forward = z_max_obj - center_z # only object boundaries, afterwards no sam prediction
            num_z_steps_backwards = center_z - z_min_obj
            corrected = False
            box = None
            point = None
            label = None
            dot_xy = (None, None)
            if prompt == 'mask': # use precise segmentation mask to prompt SAM 2
                _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    mask=entity_mask_2D,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D

            elif prompt == 'box': # use box to prompt SAM 2
                rng = np.random.default_rng(int(center['label_id']) * 1000003 + int(center_z) * 1000033)

                box = jitter_box(
                    center=center,
                    spacing_x=spacing_x,
                    spacing_y=spacing_y,
                    width=width,
                    height=height,
                    rng=rng,
                    abs_size_jitter_mm=2.0,   # maximum ±2 mm size jitter
                    abs_trans_mm=1.0,         # maximum 0–1 mm translation
                    frac_size=0.05,           # scale down jitter for small boxes
                    frac_trans=0.05
                )

                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    box=box,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh):

                    if corr:
                        corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                    else:
                        corrected_mask_2D = entity_mask_2D

                    _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=center_z,
                        obj_id=center['label_id'],
                        mask=corrected_mask_2D,
                    )
                    corrected = True

                    entity_mask_3D_annotation_simulation[center_z,:,:] = corrected_mask_2D
                else:
                    entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D_pred

            elif prompt == 'dot': # use dot to prompt SAM 2
                rng = np.random.default_rng(int(center['label_id']) * 1000003 + int(center_z) * 1000033)

                point, label = create_jittered_dot(
                    entity_mask_2D=entity_mask_2D.astype(np.uint8),
                    spacing_x=spacing_x,
                    spacing_y=spacing_y,
                    rng=rng,
                )
                
                dot_xy = (int(point[0, 0]), int(point[0, 1]))

                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    points=point,
                    labels=label,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh):

                    if corr:
                        corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                    else:
                        corrected_mask_2D = entity_mask_2D

                    _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=center_z,
                        obj_id=center['label_id'],
                        mask=corrected_mask_2D,
                    )
                    corrected = True

                    entity_mask_3D_annotation_simulation[center_z,:,:] = corrected_mask_2D
                else:
                    entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D_pred
            image_2D = np.array(Image.open(os.path.join(images_3D_path, frame_names[center_z])))
            create_comparison_plot(image_2D, entity_mask_2D_pred, entity_mask_2D, iou, dice, precision, recall, nsd_1mm, vis_path, center_z, center['label_id'])
            stats.append({'frame': frame_names[center_z],
                        'label id': center['label_id'],
                        'seed': True,
                        'corrected': corrected,
                        'total positives': np.sum((entity_mask_2D == 1)),
                        'tp': tp,
                        'fp': fp,
                        'tn': tn,
                        'fn': fn,
                        'iou': iou,
                        'dice': dice,
                        'precision': precision,
                        'recall': recall,
                        'hd_95': hd_95,
                        'nsd_1mm': nsd_1mm,
                        'nsd_3mm': nsd_3mm,
                        'box_shifted_x1': int(box[0]) if box is not None else None,
                        'box_shifted_y1': int(box[1]) if box is not None else None,
                        'box_shifted_x2': int(box[2]) if box is not None else None,
                        'box_shifted_y2': int(box[3]) if box is not None else None,
                        'box_og_x1': int(center['bbox_x1']),
                        'box_og_y1': int(center['bbox_y1']),
                        'box_og_x2': int(center['bbox_x2']),
                        'box_og_y2': int(center['bbox_y2']),
                        'point_x': dot_xy[0],
                        'point_y': dot_xy[1],
                        })

            # forward prediction
            video_segments = {} 
            for z_steps_forward in range(0, num_z_steps_forward):
                # propagate video
                video_segments = {} 
                for count, (out_frame_idx, out_obj_ids, out_mask_logits) in enumerate(predictor.propagate_in_video(inference_state, start_frame_idx=center_z+z_steps_forward+1, max_frame_num_to_track=0)): #, start_frame_idx=coordinates_center['center_z'].min())
                    video_segments[out_frame_idx] = {
                        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

                for out_frame_idx in video_segments.keys():
                    if int(out_frame_idx) == int(center_z):
                        print("Propagator returned seed frame unexpectedly")
                                        
                    corrected = False
                    image_2D = np.array(Image.open(os.path.join(images_3D_path, frame_names[out_frame_idx])))
                    entity_mask_2D_pred = video_segments[out_frame_idx][center['label_id']][0].astype('uint8')
                    entity_mask_3D_pred[out_frame_idx] = entity_mask_2D_pred
                    

                    entity_mask_2D = np.where(labeled_mask_3D[out_frame_idx,:,:] == center['label_id'], 1, 0)
                    tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                    create_comparison_plot(image_2D, entity_mask_2D_pred, entity_mask_2D, iou, dice, precision, recall, nsd_1mm, vis_path, out_frame_idx, center['label_id'])

                    if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh) and int(out_frame_idx) != int(center_z):

                        if corr:
                            corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                        else:
                            corrected_mask_2D = entity_mask_2D

                        _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                            inference_state=inference_state,
                            frame_idx=out_frame_idx,
                            obj_id=center['label_id'],
                            mask=corrected_mask_2D,
                        )
                        corrected = True

                        entity_mask_3D_annotation_simulation[out_frame_idx,:,:] = corrected_mask_2D
                    else:
                        entity_mask_3D_annotation_simulation[out_frame_idx,:,:] = entity_mask_2D_pred

                    stats.append({'frame': frame_names[out_frame_idx],
                                'label id': center['label_id'],
                                'seed': True if int(out_frame_idx) == int(center['center_z']) else False,
                                'corrected': corrected,
                                'total positives': np.sum((entity_mask_2D == 1)),
                                'tp': tp,
                                'fp': fp,
                                'tn': tn,
                                'fn': fn,
                                'iou': iou,
                                'dice': dice,
                                'precision': precision,
                                'recall': recall,
                                'hd_95': hd_95,
                                'nsd_1mm': nsd_1mm,
                                'nsd_3mm': nsd_3mm,
                                })

            # backwards prediction
            predictor.reset_state(inference_state)
            entity_mask_2D = np.where(labeled_mask_3D[center_z,:,:] == center['label_id'], 1, 0)
            corrected = False
            if prompt == 'mask': # use precise segmentation mask to prompt SAM 2
                _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    mask=entity_mask_2D,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D

            elif prompt == 'box': # use box to prompt SAM 2
                rng = np.random.default_rng(int(center['label_id']) * 1000003 + int(center_z) * 1000033)
                box = jitter_box(
                    center=center,
                    spacing_x=spacing_x,
                    spacing_y=spacing_y,
                    width=width,
                    height=height,
                    rng=rng,
                    abs_size_jitter_mm=2.0,   # maximum ±2 mm size jitter
                    abs_trans_mm=1.0,         # maximum 0–1 mm translation
                    frac_size=0.05,           # scale down jitter for small boxes
                    frac_trans=0.05
                )

                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    box=box,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh): # TODO also Haussdorf distance or NSD

                    if corr:
                        corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                    else:
                        corrected_mask_2D = entity_mask_2D

                    _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=center_z,
                        obj_id=center['label_id'],
                        mask=corrected_mask_2D,
                    )
                    corrected = True

                    entity_mask_3D_annotation_simulation[center_z,:,:] = corrected_mask_2D
                else:
                    entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D_pred

            elif prompt == 'dot': # use dot to prompt SAM 2
                rng = np.random.default_rng(int(center['label_id']) * 1000003 + int(center_z) * 1000033)

                point, label = create_jittered_dot(
                    entity_mask_2D=entity_mask_2D.astype(np.uint8),
                    spacing_x=spacing_x,
                    spacing_y=spacing_y,
                    rng=rng,
                )
                
                dot_xy = (int(point[0, 0]), int(point[0, 1]))

                _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=center_z,
                    obj_id=center['label_id'],
                    points=point,
                    labels=label,
                )
                entity_mask_2D_pred = (out_mask_logits[0] > 0.0).cpu().numpy()[0].astype('uint8')
                entity_mask_3D_pred[center_z] = entity_mask_2D_pred
                tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm  = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)

                if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh):

                    if corr:
                        corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                    else:
                        corrected_mask_2D = entity_mask_2D

                    _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=center_z,
                        obj_id=center['label_id'],
                        mask=corrected_mask_2D,
                    )
                    corrected = True

                    entity_mask_3D_annotation_simulation[center_z,:,:] = corrected_mask_2D
                else:
                    entity_mask_3D_annotation_simulation[center_z,:,:] = entity_mask_2D_pred

            image_2D = np.array(Image.open(os.path.join(images_3D_path, frame_names[center_z])))
            create_comparison_plot(image_2D, entity_mask_2D_pred, entity_mask_2D, iou, dice, precision, recall, nsd_1mm, vis_path, center_z, center['label_id'])
            stats.append({'frame': frame_names[center_z],
                        'label id': center['label_id'],
                        'seed': True,
                        'corrected': corrected,
                        'total positives': np.sum((entity_mask_2D == 1)),
                        'tp': tp,
                        'fp': fp,
                        'tn': tn,
                        'fn': fn,
                        'iou': iou,
                        'dice': dice,
                        'precision': precision,
                        'recall': recall,
                        'hd_95': hd_95,
                        'nsd_1mm': nsd_1mm,
                        'nsd_3mm': nsd_3mm,
                        'box_shifted_x1': int(box[0]) if box is not None else None,
                        'box_shifted_y1': int(box[1]) if box is not None else None,
                        'box_shifted_x2': int(box[2]) if box is not None else None,
                        'box_shifted_y2': int(box[3]) if box is not None else None,
                        'box_og_x1': int(center['bbox_x1']),
                        'box_og_y1': int(center['bbox_y1']),
                        'box_og_x2': int(center['bbox_x2']),
                        'box_og_y2': int(center['bbox_y2']),
                        'point_x': dot_xy[0],
                        'point_y': dot_xy[1],
                        })
            
            for z_steps_backwards in range(0, num_z_steps_backwards):
                video_segments = {} 
                # propagate video
                for count, (out_frame_idx, out_obj_ids, out_mask_logits) in enumerate(predictor.propagate_in_video(inference_state, start_frame_idx=center_z-z_steps_backwards-1, max_frame_num_to_track=0, reverse=True)): #, start_frame_idx=coordinates_center['center_z'].min())
                    video_segments[out_frame_idx] = {
                        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                        for i, out_obj_id in enumerate(out_obj_ids)
                    }

                for out_frame_idx in video_segments.keys():
                    if int(out_frame_idx) == int(center_z):
                        print("Propagator returned seed frame unexpectedly")
                                            
                    corrected = False
                    image_2D = np.array(Image.open(os.path.join(images_3D_path, frame_names[out_frame_idx])))
                    entity_mask_2D_pred = video_segments[out_frame_idx][center['label_id']][0].astype('uint8')
                    entity_mask_3D_pred[out_frame_idx] = entity_mask_2D_pred


                    entity_mask_2D = np.where(labeled_mask_3D[out_frame_idx,:,:] == center['label_id'], 1, 0)
                    tp, fp, tn, fn, iou, dice, precision, recall, hd_95, nsd_1mm, nsd_3mm = calc_metrics(entity_mask_2D, entity_mask_2D_pred, spacing_y, spacing_x)
                    
                    create_comparison_plot(image_2D, entity_mask_2D_pred, entity_mask_2D, iou, dice, precision, recall, nsd_1mm, vis_path, out_frame_idx, center['label_id'])

                    if (dice < dice_thresh or nsd_1mm < nsd_1mm_thresh) and int(out_frame_idx) != int(center_z):

                        if corr:
                            corrected_mask_2D = correct_large_deviation_components(entity_mask_2D_pred, entity_mask_2D, spacing_mm=(spacing_y, spacing_x))
                        else:
                            corrected_mask_2D = entity_mask_2D

                        _, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                            inference_state=inference_state,
                            frame_idx=out_frame_idx,
                            obj_id=center['label_id'],
                            mask=corrected_mask_2D,
                        )
                        corrected = True

                        entity_mask_3D_annotation_simulation[out_frame_idx,:,:] = corrected_mask_2D
                    else:
                        entity_mask_3D_annotation_simulation[out_frame_idx,:,:] = entity_mask_2D_pred

                    stats.append({'frame': frame_names[out_frame_idx],
                                'label id': center['label_id'],
                                'seed': True if int(out_frame_idx) == int(center['center_z']) else False,
                                'corrected': corrected,
                                'total positives': np.sum((entity_mask_2D == 1)),
                                'tp': tp,
                                'fp': fp,
                                'tn': tn,
                                'fn': fn,
                                'iou': iou,
                                'dice': dice,
                                'precision': precision,
                                'recall': recall,
                                'hd_95': hd_95,
                                'nsd_1mm': nsd_1mm,
                                'nsd_3mm': nsd_3mm,
                            })

            mask_3D_pred |= entity_mask_3D_pred.astype(bool)
            mask_3D_annotation_simulation |= entity_mask_3D_annotation_simulation.astype(bool)

            entity_mask_3D_pred_sitk = sitk.GetImageFromArray(entity_mask_3D_pred)
            entity_mask_3D_pred_sitk.SetOrigin(mask_3D_sitk.GetOrigin())
            entity_mask_3D_pred_sitk.SetSpacing(mask_3D_sitk.GetSpacing())
            entity_mask_3D_pred_sitk.SetDirection(mask_3D_sitk.GetDirection())
            output_path = Path(entity_masks_3D_pred_path) / f"{patient}_label_id_{center['label_id']}.nii.gz"
            sitk.WriteImage(entity_mask_3D_pred_sitk, output_path)
            del entity_mask_3D_pred, entity_mask_3D_annotation_simulation

        pd.DataFrame(stats).to_csv(Path(vis_path) / 'stats.csv')

        mask_3D_annotation_simulation_sitk = sitk.GetImageFromArray(mask_3D_annotation_simulation.astype('uint8'))
        mask_3D_annotation_simulation_sitk.SetOrigin(mask_3D_sitk.GetOrigin())
        mask_3D_annotation_simulation_sitk.SetSpacing(mask_3D_sitk.GetSpacing())
        mask_3D_annotation_simulation_sitk.SetDirection(mask_3D_sitk.GetDirection())
        output_path = Path(mask_3D_annotation_simulation_path) / f'{patient}.nii.gz'
        sitk.WriteImage(mask_3D_annotation_simulation_sitk, output_path)

        mask_3D_pred_stik = sitk.GetImageFromArray(mask_3D_pred.astype('uint8'))
        mask_3D_pred_stik.SetOrigin(mask_3D_sitk.GetOrigin())
        mask_3D_pred_stik.SetSpacing(mask_3D_sitk.GetSpacing())
        mask_3D_pred_stik.SetDirection(mask_3D_sitk.GetDirection())
        output_path = Path(masks_3D_pred_path) / f'{patient}.nii.gz'
        sitk.WriteImage(mask_3D_pred_stik, output_path)

    torch.cuda.empty_cache()
    del inference_state
    del predictor
    del out_mask_logits, video_segments
    del mask_3D_sitk
    del mask_3D_pred_stik
    del mask_3D_annotation_simulation_sitk
    del labeled_mask_3D
    gc.collect()
    return None
    



if __name__ == "__main__":
    start_method = "forkserver"
    try:
        mp.set_start_method(start_method, force=True)
    except RuntimeError:
        pass
    ctx = mp.get_context(start_method)

    def str2bool(v):
        if isinstance(v, bool): return v
        v = v.lower()
        if v in ('yes','true','t','1','y'): return True
        if v in ('no','false','f','0','n'): return False
        raise argparse.ArgumentTypeError('boolean value expected')

    parser = argparse.ArgumentParser(description='Run SAM2 segmentation')
    parser.add_argument('--prompt', type=str, choices=['box', 'mask', 'dot'], default='dot', help='Type of prompt: box, mask or dot')
    parser.add_argument('--dice_thresh', type=float, default=0.99, help='Dice threshold value')
    parser.add_argument('--nsd_1mm_thresh', type=float, default=0, help='NSD 1mm threshold')
    parser.add_argument('--corr', type=str2bool, default=True, help='True: correct realistically, tolerating small errors; False: correct with ground truth')
    parser.add_argument('--dataset_path', type=str, help='Path to the dataset')
    parser.add_argument('--model_type', type=str, default='sam2_hiera_tiny', help='select SAM 2 backbone')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel worker processes. Increase only if your GPU resources allow.')
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    prompt = args.prompt
    dice_thresh = args.dice_thresh
    nsd_1mm_thresh = args.nsd_1mm_thresh
    corr = args.corr
    model_type = args.model_type

    patients = os.listdir(dataset_path / 'SAM_2_annotation_simulation' / 'imagesTr')
    random.shuffle(patients)

    results = []
    errors = []
    warnings_list = []

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        future_to_patient = {
            ex.submit(
                process,
                model_type, dataset_path, patient, dice_thresh, nsd_1mm_thresh, prompt, corr
            ): patient
            for patient in patients
        }

        for fut in as_completed(future_to_patient):
            patient = future_to_patient[fut]
            try:
                res = fut.result()
                results.append((patient, res))
                if res:
                    row = {'patient': patient, **res} if 'patient' not in res else res
                    warnings_list.append(row)
            except Exception as e:
                tb = ''.join(traceback.format_exception(type(e), e, e.__traceback__))
                errors.append({
                    'patient': patient,
                    'error_type': type(e).__name__,
                    'error_msg': str(e),
                    'traceback': tb,
                })

    # Save warnings if any
    if warnings_list:
        pd.DataFrame(warnings_list).to_csv(
            dataset_path / f"SAM_2_annotation_simulation/warnings_video_prediction{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}.csv",
            index=False
        )

    # Save errors if any
    if errors:
        pd.DataFrame(errors).to_csv(
            dataset_path / f"SAM_2_annotation_simulation/errors_video_prediction{'_'.join(str(dice_thresh).split('.'))}_nsd_1mm_thresh_{'_'.join(str(nsd_1mm_thresh).split('.'))}_prompt_{prompt}.csv",
            index=False
        )
