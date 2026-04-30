import os
import time
import glob
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
from tqdm import tqdm
import segmentation_models_pytorch as smp

from dataset import read_rgb_img, get_patch_info_one_img
from model import MTRoad
from utils import load_config, create_output_dir_and_save_config


def crop_img_patch(img, x0, y0, x1, y1):
    return img[y0:y1, x0:x1, :]


def get_batch_img_patches(img, batch_patch_info):
    patches = []
    for _, (x0, y0), (x1, y1) in batch_patch_info:
        patch = crop_img_patch(img, x0, y0, x1, y1)
        patches.append(torch.tensor(patch, dtype=torch.float32))
    return torch.stack(patches, 0).contiguous()


def infer_one_img(net, img, config, device):
    image_size = img.shape[0]
    batch_size = config.INFER_BATCH_SIZE
    all_patch_info = get_patch_info_one_img(
        0, image_size, config.SAMPLE_MARGIN, config.PATCH_SIZE, config.INFER_PATCHES_PER_EDGE
    )

    pixel_counter = torch.zeros(img.shape[0:2], dtype=torch.float32, device=device)
    fused_surface = torch.zeros(img.shape[0:2], dtype=torch.float32, device=device)

    for offset in range(0, len(all_patch_info), batch_size):
        batch_patch_info = all_patch_info[offset: offset + batch_size]
        batch_img_patches = get_batch_img_patches(img, batch_patch_info).to(device, non_blocking=False)

        with torch.no_grad():
            patch_surfaces = net.infer_masks_and_img_features(batch_img_patches)

        for patch_index, patch_info in enumerate(batch_patch_info):
            _, (x0, y0), (x1, y1) = patch_info
            patch_surface = patch_surfaces[patch_index, :, :, 0]
            pixel_counter[y0:y1, x0:x1] += 1.0
            fused_surface[y0:y1, x0:x1] += patch_surface

    fused_surface /= torch.clamp(pixel_counter, min=1.0)
    fused_surface = torch.where(fused_surface > 0.5, 1, 0)
    return (fused_surface * 255).to(torch.uint8).cpu().numpy()


def list_test_data(dataset_name):
    if dataset_name == "massachusetts":
        image_paths = sorted(
            glob.glob("./massachusetts/test/image/*.tiff"),
            key=lambda x: (int(os.path.basename(x).split("_")[0]), int(os.path.basename(x).split("_")[1].split(".")[0])),
        )
        mask_paths = sorted(
            glob.glob("./massachusetts/test/mask/*.tif"),
            key=lambda x: (int(os.path.basename(x).split("_")[0]), int(os.path.basename(x).split("_")[1].split(".")[0])),
        )
    elif dataset_name == "CHN6_CUG":
        image_paths = sorted(
            glob.glob("./CHN6_CUG/test/image/*.jpg"),
            key=lambda x: int(os.path.basename(x).split("_")[0][2:]),
        )
        mask_paths = sorted(
            glob.glob("./CHN6_CUG/test/mask/*.png"),
            key=lambda x: int(os.path.basename(x).split("_")[0][2:]),
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return image_paths, mask_paths


def compute_binary_metrics(pred, gt):
    pred_bin = np.where(pred == 255, 1, 0).astype(np.uint8)
    gt_bin = np.where(gt == 255, 1, 0).astype(np.uint8)

    pred_tensor = torch.as_tensor(pred_bin * 255)[None, None, :, :]
    gt_tensor = torch.as_tensor(gt_bin * 255)[None, None, :, :]

    stats = smp.metrics.get_stats(pred_tensor, gt_tensor, mode="binary", threshold=0.5)
    return {
        "iou": smp.metrics.iou_score(*stats, reduction="micro-imagewise").item(),
        "f1": smp.metrics.f1_score(*stats, reduction="micro-imagewise").item(),
        "precision": smp.metrics.precision(*stats, reduction="micro-imagewise").item(),
        "recall": smp.metrics.recall(*stats, reduction="micro-imagewise").item(),
    }


def main():
    parser = ArgumentParser(description="MT-RoadNet segmentation test script")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default="result/test_segmentation")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    net = MTRoad(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    net.eval()
    net.to(device)

    image_paths, _ = list_test_data(config.DATASET)
    output_dir = create_output_dir_and_save_config(config, specified_dir=f"./{args.output_dir}")
    surface_save_dir = os.path.join(output_dir, "surface")
    os.makedirs(surface_save_dir, exist_ok=True)

    metric_sum = {"iou": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    total_inference_seconds = 0.0

    for idx in tqdm(range(len(image_paths)), desc="Testing"):
        img = read_rgb_img(image_paths[idx])

        if config.DATASET == "massachusetts":
            gt = cv2.imread(list_test_data(config.DATASET)[1][idx], cv2.IMREAD_GRAYSCALE)
            image_name = os.path.basename(image_paths[idx]).split(".")[0]
        else:
            file_name, base_name = os.path.split(image_paths[idx])
            gt_path = os.path.join(file_name.replace("image", "mask"), base_name.replace("_sat.jpg", "_mask.png"))
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            image_name = os.path.basename(image_paths[idx]).split("_sat")[0]

        start = time.time()
        pred = infer_one_img(net, img, config, device)
        total_inference_seconds += time.time() - start

        metrics = compute_binary_metrics(pred, gt)
        for k in metric_sum:
            metric_sum[k] += metrics[k]

        cv2.imwrite(os.path.join(surface_save_dir, f"{image_name}_pre.png"), pred)
        cv2.imwrite(os.path.join(surface_save_dir, f"{image_name}_gt.png"), gt)

    n = max(len(image_paths), 1)
    metric_avg = {k: v / n for k, v in metric_sum.items()}

    summary = (
        f"Dataset: {config.DATASET}\n"
        f"Num images: {len(image_paths)}\n"
        f"IoU: {metric_avg['iou']:.4f}\n"
        f"F1: {metric_avg['f1']:.4f}\n"
        f"Precision: {metric_avg['precision']:.4f}\n"
        f"Recall: {metric_avg['recall']:.4f}\n"
        f"Total inference time (s): {total_inference_seconds:.2f}\n"
        f"Average per image (s): {total_inference_seconds / n:.4f}\n"
    )

    print(summary)
    with open(os.path.join(output_dir, "test_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(summary)


if __name__ == "__main__":
    main()
