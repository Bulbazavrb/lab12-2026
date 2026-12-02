"""
Лабораторна робота № 12: Візуалізація даних з matplotlib та seaborn
Студент: Шульга Дмитро Ігорович | Група: КН-25-2 | Варіант: 12
Датасет: Wine (UCI ML Repository, ID = 109)
"""

import os
import subprocess
import sys

# Автоматична перевірка та встановлення необхідних бібліотек
REQUIRED_PACKAGES = {
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pandas": "pandas",
    "ucimlrepo": "ucimlrepo",
}

for module_name, pip_name in REQUIRED_PACKAGES.items():
    try:
        __import__(module_name)
    except ImportError:
        print(f"[!] Встановлюю відсутню бібліотеку: {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


def main() -> None:
    sns.set_theme(style="whitegrid")

    # 1. Завантаження датасету Wine (id=109) з UCI ML Repository
    print("[+] Завантаження набору даних Wine (ID = 109) з UCI...")
    wine = fetch_ucirepo(id=109)
    X = wine.data.features
    y = wine.data.targets
    df = pd.concat([X, y], axis=1)
    df["Cultivar"] = df["class"].map({1: "Сорт 1", 2: "Сорт 2", 3: "Сорт 3"})

    # 2. Первинний огляд даних
    print("\n--- Перші 5 рядків датасету ---")
    print(df.head())
    print("\n--- Описова статистика ---")
    print(df.describe().round(2))

    # 3. Гістограма розподілу вмісту алкоголю (Histogram)
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Alcohol", bins=18, kde=True, color="#2563eb")
    plt.title("Розподіл вмісту алкоголю у зразках вина")
    plt.xlabel("Вміст алкоголю (%)")
    plt.ylabel("Кількість зразків")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "1_histogram_alcohol.png"), dpi=150)
    plt.close()

    # 4. Діаграма розсіювання (Scatter Plot): Алкоголь vs Інтенсивність кольору
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Alcohol",
        y="Color_intensity",
        hue="Cultivar",
        palette="viridis",
        s=70,
    )
    plt.title("Залежність інтенсивності кольору від вмісту алкоголю")
    plt.xlabel("Вміст алкоголю (%)")
    plt.ylabel("Інтенсивність кольору")
    plt.legend(title="Сорт винограду")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "2_scatter_alcohol_color.png"), dpi=150)
    plt.close()

    # 5. Стовпчикова діаграма (Bar Plot): Середній вміст флавоноїдів за сортами
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=df,
        x="Cultivar",
        y="Flavanoids",
        hue="Cultivar",
        palette="Set2",
        legend=False,
    )
    plt.title("Середній вміст флавоноїдів для кожного сорту вина")
    plt.xlabel("Сорт винограду")
    plt.ylabel("Середній вміст флавоноїдів")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "3_barplot_flavanoids.png"), dpi=150)
    plt.close()

    # 6. Ящик з вусами (Box Plot): Розподіл яблучної кислоти та викиди
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="Cultivar",
        y="Malicacid",
        hue="Cultivar",
        palette="pastel",
        legend=False,
    )
    plt.title("Розподіл яблучної кислоти (Malic Acid) за сортами")
    plt.xlabel("Сорт винограду")
    plt.ylabel("Яблучна кислота")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "4_boxplot_malicacid.png"), dpi=150)
    plt.close()

    # 7. Теплова карта кореляцій (Heatmap) для основних показників
    cols = [
        "Alcohol",
        "Malicacid",
        "Ash",
        "Magnesium",
        "Total_phenols",
        "Flavanoids",
        "Color_intensity",
        "Proline",
    ]
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        df[cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )
    plt.title("Теплова карта кореляцій хімічних показників вина")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "5_heatmap_correlations.png"), dpi=150)
    plt.close()

    print(f"\n[+] Усі 5 графіків успішно збережено у папку:\n    {PLOTS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"\n[ПОМИЛКА]: {err}")
    finally:
        input("\nНатисніть Enter для виходу...")