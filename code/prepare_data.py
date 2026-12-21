"""Siapkan dataset.

Contoh:
  python prepare_data.py --raw_dir /path/kaggle_plastic_waste --real_raw_dir /path/bank_sampah
"""
import argparse

import config
import data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw_dir", help="Folder dataset Kaggle (Plastic Waste Image Dataset) hasil ekstrak")
    ap.add_argument("--real_raw_dir", help="Folder foto real-world bank sampah (subfolder per kelas)")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR))
    ap.add_argument("--counts", type=int, nargs=3, metavar=("BOTTLE", "CUP", "BAG"),
                    default=[500, 350, 150], help="Jumlah subset per kelas (default 500 350 150)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--priority_tag", default="taco_",
                    help="penanda nama berkas domain lapangan yang diprioritaskan saat sampling "
                         "(kosongkan dengan '' untuk sampling acak murni)")
    ap.add_argument("--priority_frac", type=float, default=0.5,
                    help="porsi maksimum citra prioritas per kelas (default 0.5)")
    ap.add_argument("--real_adapt_frac", type=float, default=0.0,
                    help="Protokol B: porsi foto real-world yang dipakai untuk adaptasi domain "
                         "(mis. 0.4). Default 0.0 = Protokol A, uji eksternal murni.")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if not a.raw_dir and not a.real_raw_dir:
        ap.error("Isi --raw_dir dan/atau --real_raw_dir")
    from pathlib import Path
    root = Path(a.data_dir)
    if a.raw_dir:
        counts = dict(zip(config.CLASS_NAMES, a.counts))
        data.prepare_public_dataset(a.raw_dir, root / "public", counts=counts,
                                    seed=a.seed, overwrite=a.overwrite,
                                    priority_tag=a.priority_tag or None,
                                    priority_frac=a.priority_frac)
    if a.real_raw_dir:
        data.prepare_real_world(a.real_raw_dir, root / "real_world", overwrite=a.overwrite,
                                adapt_frac=a.real_adapt_frac, seed=a.seed,
                                adapt_dir=root / "real_world_adapt")
        if a.real_adapt_frac > 0:
            if not a.raw_dir:
                ap.error("--real_adapt_frac butuh --raw_dir (citra adaptasi masuk ke split train)")
            data.merge_into_train(root / "real_world_adapt", root / "public" / "train")


if __name__ == "__main__":
    main()
