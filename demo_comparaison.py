"""
demo_comparaison.py
Lance le DQN et le DDPG dans deux fenêtres côte à côte.
Conditions identiques : même environnement, même position de départ.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from env_robot import RobotEnv
from env_robot_continu import RobotEnvContinu
from dqn_agent import AgentDQN
from ddpg_agent import AgentDDPG

# ===== Création des deux environnements identiques =====
env_dqn = RobotEnv()
env_ddpg = RobotEnvContinu()

# ===== Chargement des deux agents entraînés =====
agent_dqn = AgentDQN()
agent_dqn.reseau.load_state_dict(torch.load("dqn_modele.pth"))
agent_dqn.epsilon = 0.0  # Plus d'exploration

agent_ddpg = AgentDDPG()
agent_ddpg.acteur.load_state_dict(torch.load("ddpg_modele.pth"))
agent_ddpg.bruit = 0.0  # Plus de bruit
agent_ddpg.pas_exploration = 0

# ===== Reset des deux environnements =====
etat_dqn = env_dqn.reset()
etat_ddpg = env_ddpg.reset()

# ===== Préparer la fenêtre avec 2 sous-graphiques côte à côte =====
fig, (ax_dqn, ax_ddpg) = plt.subplots(1, 2, figsize=(14, 7))

# Variables pour tracer les trajectoires
traj_dqn_x = [env_dqn.pos[0]]
traj_dqn_y = [env_dqn.pos[1]]
traj_ddpg_x = [env_ddpg.pos[0]]
traj_ddpg_y = [env_ddpg.pos[1]]

# Variables d'état
dqn_fini = False
ddpg_fini = False
dqn_succes = False
ddpg_succes = False
dqn_pas = 0
ddpg_pas = 0

print("Démonstration côte à côte : DQN vs DDPG")
print("-" * 50)

# ===== Boucle principale =====
for t in range(300):

    # ----- DQN -----
    if not dqn_fini:
        action_dqn = agent_dqn.choisir_action(etat_dqn)
        etat_dqn, r_dqn, dqn_fini = env_dqn.step(action_dqn)
        traj_dqn_x.append(env_dqn.pos[0])
        traj_dqn_y.append(env_dqn.pos[1])
        dqn_pas += 1
        if dqn_fini and r_dqn >= 100:
            dqn_succes = True

    # ----- DDPG -----
    if not ddpg_fini:
        action_ddpg = agent_ddpg.choisir_action(etat_ddpg)
        etat_ddpg, r_ddpg, ddpg_fini = env_ddpg.step(action_ddpg)
        traj_ddpg_x.append(env_ddpg.pos[0])
        traj_ddpg_y.append(env_ddpg.pos[1])
        ddpg_pas += 1
        if ddpg_fini and r_ddpg >= 100:
            ddpg_succes = True

    # ----- Affichage DQN (gauche) -----
    ax_dqn.clear()
    ax_dqn.set_xlim(0, env_dqn.taille)
    ax_dqn.set_ylim(0, env_dqn.taille)
    for (ox, oy, r) in env_dqn.obstacles:
        ax_dqn.add_patch(plt.Circle((ox, oy), r, color='black'))
    ax_dqn.plot(env_dqn.cible[0], env_dqn.cible[1], 'k*', markersize=20)
    # Trajectoire
    ax_dqn.plot(traj_dqn_x, traj_dqn_y, 'b-', linewidth=2, alpha=0.5)
    # Robot
    ax_dqn.plot(env_dqn.pos[0], env_dqn.pos[1], 'bo', markersize=12)
    dx = 0.5 * np.cos(env_dqn.angle)
    dy = 0.5 * np.sin(env_dqn.angle)
    ax_dqn.arrow(env_dqn.pos[0], env_dqn.pos[1], dx, dy,
                 head_width=0.2, head_length=0.2, fc='blue', ec='blue')
    titre_dqn = f"DQN (Wang 2022) - Pas : {dqn_pas}"
    if dqn_fini:
        if dqn_succes:
            titre_dqn += " - CIBLE ATTEINTE !"
        else:
            titre_dqn += " - ÉCHEC"
    ax_dqn.set_title(titre_dqn, fontsize=12, fontweight='bold', color='blue')
    ax_dqn.grid(True, alpha=0.3)
    ax_dqn.set_aspect('equal')

    # ----- Affichage DDPG (droite) -----
    ax_ddpg.clear()
    ax_ddpg.set_xlim(0, env_ddpg.taille)
    ax_ddpg.set_ylim(0, env_ddpg.taille)
    for (ox, oy, r) in env_ddpg.obstacles:
        ax_ddpg.add_patch(plt.Circle((ox, oy), r, color='black'))
    ax_ddpg.plot(env_ddpg.cible[0], env_ddpg.cible[1], 'k*', markersize=20)
    # Trajectoire
    ax_ddpg.plot(traj_ddpg_x, traj_ddpg_y, 'g-', linewidth=2, alpha=0.5)
    # Robot
    ax_ddpg.plot(env_ddpg.pos[0], env_ddpg.pos[1], 'go', markersize=12)
    dx = 0.5 * np.cos(env_ddpg.angle)
    dy = 0.5 * np.sin(env_ddpg.angle)
    ax_ddpg.arrow(env_ddpg.pos[0], env_ddpg.pos[1], dx, dy,
                  head_width=0.2, head_length=0.2, fc='green', ec='green')
    titre_ddpg = f"DDPG amélioré (2024) - Pas : {ddpg_pas}"
    if ddpg_fini:
        if ddpg_succes:
            titre_ddpg += " - CIBLE ATTEINTE !"
        else:
            titre_ddpg += " - ÉCHEC"
    ax_ddpg.set_title(titre_ddpg, fontsize=12, fontweight='bold', color='green')
    ax_ddpg.grid(True, alpha=0.3)
    ax_ddpg.set_aspect('equal')

    plt.suptitle("Comparaison visuelle : DQN vs DDPG amélioré",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.pause(0.05)

    # Arrêt si les deux ont fini
    if dqn_fini and ddpg_fini:
        break

# ===== Résumé final =====
print(f"\nDQN  : {dqn_pas} pas - {'SUCCÈS' if dqn_succes else 'ÉCHEC'}")
print(f"DDPG : {ddpg_pas} pas - {'SUCCÈS' if ddpg_succes else 'ÉCHEC'}")
print("\nFerme la fenêtre pour quitter.")
plt.show()