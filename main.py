import librosa
import numpy as np

from results.plots import plot_results
from utils.mask import create_mask
from utils.metrics import psnr, sparsity
from utils.voiced_unvoiced import split_voiced_unvoiced

from dictionaries import dct_dict, dft_dict, stft_dict, gabor_dict

from pystoi import stoi


# ---------- CONFIG ----------
FILES = [
    "data/crema/sample1.wav",
    "data/crema/sample2.wav",
    "data/crema/sample3.wav"
]


# ---------- STOI FUNCTION ----------
def compute_stoi(sr, original, reconstructed):
    try:
        min_len = min(len(original), len(reconstructed))

        if min_len < 1000:
            return 0

        orig = original[:min_len].flatten()
        recon = reconstructed[:min_len].flatten()

        return stoi(orig, recon, sr, extended=False)

    except Exception as e:
        print("STOI error:", e)
        return 0


# ---------- MAIN ----------
all_results = {}

for file in FILES:
    print(f"\nProcessing: {file}")

    signal, sr = librosa.load(file, sr=16000)
    signal = signal / np.max(np.abs(signal))

    # ---------- SPLIT ----------
    voiced_sig, unvoiced_sig = split_voiced_unvoiced(signal, sr)

    print("Voiced length:", len(voiced_sig))
    print("Unvoiced length:", len(unvoiced_sig))

    file_results = {}

    # ---------- RUN FOR BOTH ----------
    for part_name, part_signal in [("Voiced", voiced_sig), ("Unvoiced", unvoiced_sig)]:

        print(f"\n--- {part_name} ---")

        if len(part_signal) < 1000:
            print("Skipped (too short)")
            continue

        observed, mask = create_mask(part_signal, 0.3)

        results = {}

        # ---------- DCT ----------
        X = dct_dict.transform(observed)
        threshold = np.percentile(np.abs(X), 90)
        X[np.abs(X) < threshold] = 0
        recon = dct_dict.inverse(X)

        results["DCT"] = {
            "psnr": psnr(part_signal, recon),
            "stoi": compute_stoi(sr, part_signal, recon),
            "sparsity": sparsity(X)
        }

        # ---------- DFT ----------
        X = dft_dict.transform(observed)
        threshold = np.percentile(np.abs(X), 90)
        X[np.abs(X) < threshold] = 0
        recon = dft_dict.inverse(X)

        results["DFT"] = {
            "psnr": psnr(part_signal, recon),
            "stoi": compute_stoi(sr, part_signal, recon),
            "sparsity": sparsity(X)
        }

        # ---------- STFT ----------
        Z = stft_dict.transform(observed)
        threshold = np.percentile(np.abs(Z), 90)
        Z[np.abs(Z) < threshold] = 0
        recon = stft_dict.inverse(Z)

        results["STFT"] = {
            "psnr": psnr(part_signal[:len(recon)], recon),
            "stoi": compute_stoi(sr, part_signal, recon),
            "sparsity": sparsity(Z.flatten())
        }

        # ---------- Gabor ----------
        S = gabor_dict.transform(observed)
        recon = gabor_dict.inverse(S, len(part_signal))

        results["Gabor"] = {
            "psnr": psnr(part_signal[:len(recon)], recon),
            "stoi": compute_stoi(sr, part_signal, recon),
            "sparsity": sparsity(S.flatten())
        }

        file_results[part_name] = results

    all_results[file] = file_results


# ---------- PRINT RESULTS ----------
print("\n================ FINAL RESULTS ================\n")

for file, parts in all_results.items():
    print(f"\nResults for {file}")

    for part_name, res in parts.items():
        print(f"\n{part_name}:")
        for method, values in res.items():
            print(method, values)


# ---------- AVERAGE RESULTS ----------
methods = ["DCT", "DFT", "STFT", "Gabor"]
avg_results = {}

for method in methods:
    psnr_list = []
    stoi_list = []
    sparsity_list = []

    for file in all_results:
        for part in all_results[file]:  # Voiced / Unvoiced
            if method in all_results[file][part]:
                psnr_list.append(all_results[file][part][method]["psnr"])
                stoi_list.append(all_results[file][part][method]["stoi"])
                sparsity_list.append(all_results[file][part][method]["sparsity"])

    if len(psnr_list) > 0:
        avg_results[method] = {
            "psnr": np.mean(psnr_list),
            "stoi": np.mean(stoi_list),
            "sparsity": np.mean(sparsity_list),
        }


print("\n================ AVERAGE RESULTS ================\n")

for k, v in avg_results.items():
    print(k, v)


# ---------- PLOTS ----------
plot_results(avg_results)