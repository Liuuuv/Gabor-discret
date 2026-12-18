import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base_import import*
from plot_window import plot_window


















if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(14, 10)) ## changer 1er argument accordement
    # plt.subplots_adjust(hspace=1.5)
    plt.subplots_adjust(
        top=0.95,      # Espace au-dessus du premier graphique (1.0 = bord haut)
        bottom=0.05,   # Espace en-dessous du dernier graphique (0.0 = bord bas)
        hspace=0.8     # Espace entre les graphiques
    )
    
    plot_window(d_window=d_window, ax=axes[0])
    plt.show()