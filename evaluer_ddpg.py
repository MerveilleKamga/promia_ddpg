"""
evaluer_ddpg.py
Charge le DDPG entraîné et le montre en action.
"""

import matplotlib.pyplot as plt
import torch
from env_robot_continu import RobotEnvContinu
from ddpg_agent import AgentDDPG

env = RobotEnvContinu()
agent = AgentDDPG()
agent.acteur.load_state_dict(torch.load("ddpg_modele.pth"))

# CORRECTION : désactiver le bruit ET la phase d'exploration
agent.bruit = 0.0
agent.pas_exploration = 0  # On saute la phase d'exploration aléatoire

etat = env.reset()
plt.figure(figsize=(8, 8))

print("Démonstration du DDPG entraîné...")

for t in range(300):
    action = agent.choisir_action(etat)
    etat, r, fini = env.step(action)
    env.afficher()
    if fini:
        if r >= 100:
            print(f"Cible atteinte au pas {t} !")
        else:
            print(f"Échec au pas {t}.")
        break

plt.show()