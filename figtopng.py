from pathlib import Path
from scipy.io import loadmat
import matplotlib.pyplot as plt
import numpy as np


def extract_lines_and_labels(obj, lines=None, meta=None):
    """Recursively searches the MATLAB figure structure for line data and titles."""
    if lines is None:
        lines = []
    if meta is None:
        meta = {"title": "", "xlabel": "", "ylabel": ""}

    if isinstance(obj, dict):
        for key in ["Title", "XLabel", "YLabel"]:
            if key in obj and isinstance(obj[key], dict):
                props = obj[key].get("properties", {})
                if isinstance(props, dict) and "String" in props:
                    meta[key.lower()] = str(props["String"])

        props = obj.get("properties", obj)
        if isinstance(props, dict) and "XData" in props and "YData" in props:
            x = np.squeeze(props["XData"])
            y = np.squeeze(props["YData"])
            label = str(props.get("DisplayName", ""))
            if x.size > 0 and y.size > 0:
                lines.append((x, y, label))

        for value in obj.values():
            extract_lines_and_labels(value, lines, meta)

    elif isinstance(obj, (list, tuple, np.ndarray)):
        if isinstance(obj, np.ndarray) and obj.dtype != object:
            return lines, meta
        for item in np.ravel(obj):
            extract_lines_and_labels(item, lines, meta)

    return lines, meta


def convert_all_figs_in_project():
    # Uses the directory where this script is located as the project root
    root_dir = Path(__file__).resolve().parent

    # Recursively find all .fig files across the root directory and all subfolders
    fig_files = list(root_dir.rglob("*.fig"))

    if not fig_files:
        print(f"No .fig files found anywhere inside '{root_dir}'.")
        return

    print(f"Found {len(fig_files)} .fig file(s). Starting conversion...\n")

    for fig_file in fig_files:
        # Save in the exact same directory with the exact same name (.png)
        save_file = fig_file.with_suffix(".png")
        rel_path = fig_file.relative_to(root_dir)

        try:
            mat_data = loadmat(str(fig_file), simplify_cells=True)
            lines, meta = extract_lines_and_labels(mat_data)

            if not lines:
                print(
                    f"[Skipped] {rel_path}: Could not extract standard 2D line data (may be v7.3/MCOS or a 3D/heatmap plot)."
                )
                continue

            plt.figure(figsize=(8, 5))
            has_legend = False
            for x, y, label in lines:
                if label:
                    plt.plot(x, y, label=label)
                    has_legend = True
                else:
                    plt.plot(x, y)

            if meta["title"]:
                plt.title(meta["title"])
            if meta["xlabel"]:
                plt.xlabel(meta["xlabel"])
            if meta["ylabel"]:
                plt.ylabel(meta["ylabel"])
            if has_legend:
                plt.legend()

            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()

            plt.savefig(save_file, dpi=300)
            plt.close()
            print(f"[Success] {rel_path} -> {save_file.name}")

        except NotImplementedError:
            print(
                f"[Error] {rel_path}: Saved in MATLAB v7.3 (HDF5) format, which scipy cannot read."
            )
        except Exception as e:
            print(f"[Error] {rel_path}: {e}")


if __name__ == "__main__":
    convert_all_figs_in_project()
