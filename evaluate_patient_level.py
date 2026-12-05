"""Compute patient-level metrics from the per-cross-section score sheets."""

import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import os


ratios = []
th = 0.5

BASE_SAVE_PATH = os.environ.get(
    "DAAD_CONFUSION_BASE_SAVE_PATH",
    os.environ.get(
        "SIMPLENET_CONFUSION_BASE_SAVE_PATH",
        "./models/0/savefile",
    ),
)

EXCEL_PATH = os.path.join(BASE_SAVE_PATH, "excel")


def collect_patient_ratio(excel_path):
    scores_df = pd.read_excel(excel_path)
    scores = scores_df["Scores"].values

    # A cross-section is abnormal only when its score strictly exceeds tau.
    greater_than_th = len([score for score in scores if score > th])
    total_data = len(scores)
    ratio = greater_than_th / total_data * 100

    title = excel_path.split('/')[-1].replace('_scores.xlsx', '')
    ratios.append({"File": title, "Ratio": ratio})


score_files = [
    filename for filename in os.listdir(EXCEL_PATH)
    if filename.endswith("_scores.xlsx") and (filename.startswith("N_") or filename.startswith("D_"))
]

def score_sort_key(filename):
    title = filename.replace("_scores.xlsx", "")
    label, index = title.split("_", 1)
    return (0 if label == "N" else 1, int(index))

for score_file in sorted(score_files, key=score_sort_key):
    collect_patient_ratio(os.path.join(EXCEL_PATH, score_file))


ratios_df = pd.DataFrame(ratios)


d_ratios = ratios_df[ratios_df["File"].str.startswith("D")]["Ratio"]
n_ratios = ratios_df[ratios_df["File"].str.startswith("N")]["Ratio"]


y_true = [1] * len(d_ratios) + [0] * len(n_ratios)
y_scores = list(d_ratios) + list(n_ratios)


fpr, tpr, _ = roc_curve(y_true, y_scores)
auroc = auc(fpr, tpr)

ap_score = average_precision_score(y_true, y_scores)


precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_scores)
auprc = auc(recall_curve, precision_curve)


total_images = int(os.environ.get("DAAD_TEST_TOTAL_IMAGES", os.environ.get("SIMPLENET_TEST_TOTAL_IMAGES", "0")))
total_seconds = float(os.environ.get("DAAD_TEST_TOTAL_SECONDS", os.environ.get("SIMPLENET_TEST_TOTAL_SECONDS", "0")))
num_datasets = int(os.environ.get("DAAD_TEST_NUM_DATASETS", os.environ.get("SIMPLENET_TEST_NUM_DATASETS", "0")))
seconds_per_image = total_seconds / total_images if total_images else 0
images_per_second = total_images / total_seconds if total_seconds else 0
seconds_per_dataset = total_seconds / num_datasets if num_datasets else 0

print(f"AUROC: {auroc:.3f}")
print(f"AUPRC: {auprc:.3f}")
print(f"Average Precision (AP): {ap_score:.3f}")
print(f"Test total images: {total_images}")
print(f"Test total time (sec): {total_seconds:.6f}")
print(f"Seconds per image: {seconds_per_image:.8f}")
print(f"Images per second: {images_per_second:.3f}")
print(f"Seconds per patient/dataset: {seconds_per_dataset:.6f}")


PARENT_PATH = os.path.dirname(os.path.dirname(os.path.dirname(BASE_SAVE_PATH)))
evaluation_results_path = os.path.join(PARENT_PATH, "evaluation_results.txt")

# evaluation_results_path = os.path.join(BASE_SAVE_PATH, "evaluation_results.txt")


df = ratios_df.copy()


df["Label"] = df["File"].apply(lambda x: "Disease" if x.startswith("D") else "Normal")


group_stats = df.groupby("Label")["Ratio"].agg(["mean", "std", "min", "max", "count"])
print("=== Group-wise Ratio Statistics ===")
print(group_stats)

with open(evaluation_results_path, "w") as file:
    file.write("Evaluation Results\n")
    file.write("==================\n")
    file.write(f"AUROC: {auroc:.3f}\n")
    file.write(f"AUPRC: {auprc:.3f}\n")
    file.write(f"Average Precision (AP): {ap_score:.3f}\n")
    file.write("\n\nTest Speed\n")
    file.write("==========\n")
    file.write(f"Total test images: {total_images}\n")
    file.write(f"Total test time (sec): {total_seconds:.6f}\n")
    file.write(f"Seconds per image: {seconds_per_image:.8f}\n")
    file.write(f"Images per second: {images_per_second:.3f}\n")
    file.write(f"Seconds per patient/dataset: {seconds_per_dataset:.6f}\n")
    file.write("\n\nGroup-wise Abnormal Ratio Statistics\n")
    file.write("====================================\n")
    file.write(group_stats.to_string())
    file.write("\n")

print(f"Evaluation results saved at: {evaluation_results_path}")
