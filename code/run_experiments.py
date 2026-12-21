"""Jalankan skenario E1-E5 (3 run per skenario) dengan ResNet50 dua tahap.

Contoh:
  python run_experiments.py                       # semua skenario, 3 run
  python run_experiments.py --experiments E1 E3   # sebagian saja
Run yang sudah selesai (metrics.json ada) dilewati, sehingga aman dilanjutkan
setelah Colab terputus. Gunakan --force untuk mengulang.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tensorflow import keras

import config
import data
import evaluation
import losses
import model as model_lib


def metrics():
    """macro-F1 ikut dihitung agar bisa dipantau callback (skala sama untuk semua loss)."""
    return ["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")]


def callbacks(ckpt_path):
    mon, mode = config.MONITOR, config.MONITOR_MODE
    return [
        keras.callbacks.EarlyStopping(monitor=mon, mode=mode,
                                      patience=config.EARLY_STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor=mon, mode=mode, factor=config.RLROP_FACTOR,
                                          patience=config.RLROP_PATIENCE,
                                          min_lr=config.RLROP_MIN_LR),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor=mon, mode=mode,
                                        save_best_only=True, save_weights_only=True),
    ]


def history_frame(h, stage):
    df = pd.DataFrame(h.history)
    df.insert(0, "epoch", range(1, len(df) + 1))
    df.insert(0, "stage", stage)
    return df


def run_one(exp_id, spec, run_idx, seed, args):
    run_dir = Path(args.results_dir) / exp_id / f"run{run_idx}"
    if (run_dir / "metrics.json").exists() and not args.force:
        print(f"[skip] {exp_id} run{run_idx} sudah selesai")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n===== {exp_id} ({spec['label']}) run {run_idx}/{args.runs} seed={seed} =====")

    keras.utils.set_random_seed(seed)
    pub = Path(args.data_dir) / "public"
    train_gen = data.make_train_generator(pub / "train", seed)
    val_gen = data.make_eval_generator(pub / "val")
    test_gen = data.make_eval_generator(pub / "test")

    mode = spec.get("alpha", "balanced")
    if mode == "balanced":
        alpha = losses.balanced_class_weights(train_gen.classes, config.NUM_CLASSES)
    elif mode == "none":
        alpha = None                      # focal loss bentuk dasar Lin et al. (2017), alpha = 1
    elif mode == "cb":
        alpha = losses.class_balanced_weights(train_gen.classes, config.NUM_CLASSES, spec["beta"])
    else:
        raise ValueError(f"mode alpha tidak dikenal: {mode}")
    print(f"alpha ({mode}):", None if alpha is None else dict(zip(config.CLASS_NAMES, alpha.round(3))))
    loss = losses.build_loss(spec, alpha)

    mdl, base = model_lib.build_model(args.weights)

    # ---- Tahap 1: backbone beku
    model_lib.freeze_backbone(base)
    mdl.compile(optimizer=keras.optimizers.Adam(config.LR_STAGE1), loss=loss, metrics=metrics())
    h1 = mdl.fit(train_gen, validation_data=val_gen, epochs=args.epochs1,
                 callbacks=callbacks(run_dir / "stage1_best.weights.h5"), verbose=2)

    # ---- Tahap 2: fine-tuning blok conv5
    model_lib.unfreeze_conv5(base, args.fine_tune_from)
    mdl.compile(optimizer=keras.optimizers.Adam(config.LR_STAGE2), loss=loss, metrics=metrics())
    h2 = mdl.fit(train_gen, validation_data=val_gen, epochs=args.epochs2,
                 callbacks=callbacks(run_dir / "best.weights.h5"), verbose=2)

    hist = pd.concat([history_frame(h1, 1), history_frame(h2, 2)], ignore_index=True)
    hist.to_csv(run_dir / "history.csv", index=False)

    # ---- Evaluasi (TTA jadi hasil utama; versi polos tetap disimpan untuk ablasi)
    tta = config.USE_TTA
    result = {
        "experiment": exp_id, "run": run_idx, "seed": seed,
        "loss": spec["loss"], "gamma": spec["gamma"], "preprocess": config.PREPROCESS,
        "domain_aug": bool(config.DOMAIN_AUG), "tta": bool(tta),
        "fine_tune_from": int(args.fine_tune_from),
        "alpha_mode": mode, "beta": spec.get("beta"),
        "alpha": None if alpha is None else dict(zip(config.CLASS_NAMES, [float(a) for a in alpha])),
        "epochs_run": {"stage1": len(h1.history["loss"]), "stage2": len(h2.history["loss"])},
    }

    def eval_both(gen, key, title):
        plain = evaluation.evaluate_generator(mdl, gen, tta=False)
        result[key] = evaluation.evaluate_generator(mdl, gen, tta=True) if tta else plain
        if tta:
            result[key + "_plain"] = plain
        evaluation.plot_confusion_matrix(result[key]["confusion_matrix"],
                                         run_dir / f"confusion_{key}.png",
                                         f"{exp_id} run{run_idx} - {title}")

    eval_both(test_gen, "public_test", "Test publik")

    rw_dir = Path(args.data_dir) / "real_world"
    if rw_dir.exists():
        eval_both(data.make_eval_generator(rw_dir), "real_world", "Real-world")
    else:
        print(f"[peringatan] {rw_dir} tidak ada: evaluasi generalisasi dilewati")

    # evaluasi tambahan pada himpunan uji lain (mis. 78 foto uji Protokol B) untuk
    # perbandingan A vs B pada set uji yang SAMA
    if args.eval_extra:
        ex_dir = Path(args.eval_extra)
        if ex_dir.exists():
            eval_both(data.make_eval_generator(ex_dir), "real_world_b78", "Real-world 78 foto")
        else:
            print(f"[peringatan] {ex_dir} tidak ada: evaluasi tambahan dilewati")

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    # Bobot checkpoint (~95 MB x 2 per run) tidak dipakai lagi setelah evaluasi karena
    # EarlyStopping(restore_best_weights=True) sudah memulihkan bobot terbaik di memori.
    # Menyimpannya untuk 18 run akan menghabiskan kuota disk /kaggle/working.
    if not args.keep_weights:
        for w in run_dir.glob("*.weights.h5"):
            w.unlink(missing_ok=True)
    for key, label in (("public_test", "test publik"), ("real_world", "real-world "),
                       ("real_world_b78", "real-world78")):
        if key not in result:
            continue
        m = result[key]
        print(f"-> {label}: acc={m['accuracy']:.3f} macroR={m['macro_recall']:.3f} "
              f"macroF1={m['macro_f1']:.3f}" + (" [TTA]" if m.get("tta") else ""))
        if key + "_plain" in result:
            q = result[key + "_plain"]
            print(f"   (tanpa TTA   : acc={q['accuracy']:.3f} macroR={q['macro_recall']:.3f} "
                  f"macroF1={q['macro_f1']:.3f})")
        print("   recall/kelas:", {c: round(v, 3) for c, v in m["per_class_recall"].items()})
    keras.backend.clear_session()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--experiments", nargs="+", default=list(config.EXPERIMENTS),
                    choices=list(config.EXPERIMENTS))
    ap.add_argument("--runs", type=int, default=config.N_RUNS)
    ap.add_argument("--run_start", type=int, default=1, help="mulai dari run ke-n (mis. 4 untuk seed 45)")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR))
    ap.add_argument("--results_dir", default=str(config.RESULTS_DIR))
    ap.add_argument("--weights", default="imagenet", help="'imagenet' atau 'none' (uji cepat)")
    ap.add_argument("--epochs1", type=int, default=config.EPOCHS_STAGE1)
    ap.add_argument("--epochs2", type=int, default=config.EPOCHS_STAGE2)
    ap.add_argument("--preprocess", default=config.PREPROCESS, choices=["imagenet", "caffe"],
                    help="imagenet = sesuai Bab III (default); caffe = pembanding gaya Keras")
    ap.add_argument("--domain_aug", default="on", choices=["on", "off"],
                    help="augmentasi latar/fotometrik untuk menutup jarak domain (default on)")
    ap.add_argument("--tta", default="on", choices=["on", "off"],
                    help="rata-rata softmax atas 4 cerminan saat evaluasi (default on)")
    ap.add_argument("--fine_tune_from", type=int, default=config.FINE_TUNE_FROM,
                    help="layer awal yang di-unfreeze pada tahap 2 (143 = blok conv5 sesuai Bab III; "
                         "coba 80 bila model underfitting)")
    ap.add_argument("--keep_weights", action="store_true",
                    help="simpan berkas bobot tiap run (~190 MB/run; default dihapus "
                         "setelah evaluasi agar disk Kaggle tidak penuh)")
    ap.add_argument("--eval_extra", default=None,
                    help="folder uji tambahan (per kelas), mis. data_extra/real78")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    config.PREPROCESS = a.preprocess
    config.DOMAIN_AUG = a.domain_aug == "on"
    config.USE_TTA = a.tta == "on"
    if a.weights.lower() == "none":
        a.weights = None

    for exp_id in a.experiments:
        for r in range(a.run_start, a.runs + 1):
            seed = config.RUN_SEEDS[(r - 1) % len(config.RUN_SEEDS)]
            run_one(exp_id, config.EXPERIMENTS[exp_id], r, seed, a)
    print("\nSelesai. Jalankan: python report.py")


if __name__ == "__main__":
    main()
