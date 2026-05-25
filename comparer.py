"""
comparer.py
Compare le DQN et le DDPG sur des courbes faciles à lire.
"""

import numpy as np
import matplotlib.pyplot as plt

# Charger les résultats
dqn_r = np.load("dqn_recompenses.npy")
dqn_s = np.load("dqn_succes.npy")
dqn_p = np.load("dqn_pas.npy")

ddpg_r = np.load("ddpg_recompenses.npy")
ddpg_s = np.load("ddpg_succes.npy")
ddpg_p = np.load("ddpg_pas.npy")


def moyenne_glissante(x, fenetre=20):
    return np.convolve(x, np.ones(fenetre)/fenetre, mode='valid')


fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Courbe 1 : récompense
m_dqn = moyenne_glissante(dqn_r)
m_ddpg = moyenne_glissante(ddpg_r)
axes[0].plot(range(19, len(dqn_r)), m_dqn, 'b-', linewidth=2, label='DQN (Wang)')
axes[0].plot(range(19, len(ddpg_r)), m_ddpg, 'g-', linewidth=2, label='DDPG amélioré')
axes[0].set_title('Récompense cumulée')
axes[0].set_xlabel('Épisode')
axes[0].set_ylabel('Récompense')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# Courbe 2 : taux de succès
m_dqn_s = moyenne_glissante(dqn_s) * 100
m_ddpg_s = moyenne_glissante(ddpg_s) * 100
axes[1].plot(range(19, len(dqn_s)), m_dqn_s, 'b-', linewidth=2, label='DQN (Wang)')
axes[1].plot(range(19, len(ddpg_s)), m_ddpg_s, 'g-', linewidth=2, label='DDPG amélioré')
axes[1].set_title('Taux de succès (%)')
axes[1].set_xlabel('Épisode')
axes[1].set_ylabel('Succès (%)')
axes[1].set_ylim(0, 105)
axes[1].legend(loc='lower right')
axes[1].grid(True, alpha=0.3)

# Courbe 3 : nombre de pas
m_dqn_p = moyenne_glissante(dqn_p)
m_ddpg_p = moyenne_glissante(ddpg_p)
axes[2].plot(range(19, len(dqn_p)), m_dqn_p, 'b-', linewidth=2, label='DQN (Wang)')
axes[2].plot(range(19, len(ddpg_p)), m_ddpg_p, 'g-', linewidth=2, label='DDPG amélioré')
axes[2].set_title('Nombre de pas par épisode')
axes[2].set_xlabel('Épisode')
axes[2].set_ylabel('Pas')
axes[2].legend(loc='upper right')
axes[2].grid(True, alpha=0.3)

plt.suptitle('Comparaison DQN vs DDPG amélioré', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("comparaison.png", dpi=100, bbox_inches='tight')
print("Image sauvegardée : comparaison.png")
plt.show()

# Tableau récapitulatif
print("\n" + "=" * 60)
print("TABLEAU RÉCAPITULATIF")
print("=" * 60)
print(f"{'Indicateur':<35} {'DQN':>10} {'DDPG':>10}")
print("-" * 60)
print(f"{'Récompense finale (moy. 50 ep.)':<35} "
      f"{np.mean(dqn_r[-50:]):>10.1f} {np.mean(ddpg_r[-50:]):>10.1f}")
print(f"{'Taux de succès final (%)':<35} "
      f"{np.mean(dqn_s[-50:])*100:>10.1f} {np.mean(ddpg_s[-50:])*100:>10.1f}")
print(f"{'Pas moyens (50 derniers épisodes)':<35} "
      f"{np.mean(dqn_p[-50:]):>10.1f} {np.mean(ddpg_p[-50:]):>10.1f}")
print("=" * 60)