import matplotlib.pyplot as plt
import os

def plot_results(results):
    os.makedirs("results", exist_ok=True)

    names = list(results.keys())

    psnr_vals = [results[k]['psnr'] for k in names]
    stoi_vals = [results[k]['stoi'] for k in names]
    sparsity_vals = [results[k]['sparsity'] for k in names]

    # ---------- PSNR ----------
    plt.figure()
    plt.bar(names, psnr_vals)
    plt.title("PSNR Comparison")
    plt.xlabel("Dictionary")
    plt.ylabel("PSNR")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("results/psnr.png")
    plt.close()

    # ---------- STOI ----------
    plt.figure()
    plt.bar(names, stoi_vals)
    plt.title("STOI Comparison")
    plt.xlabel("Dictionary")
    plt.ylabel("STOI")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("results/stoi.png")
    plt.close()

    # ---------- Sparsity ----------
    plt.figure()
    plt.bar(names, sparsity_vals)
    plt.title("Sparsity Comparison")
    plt.xlabel("Dictionary")
    plt.ylabel("Sparsity")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("results/sparsity.png")
    plt.close()