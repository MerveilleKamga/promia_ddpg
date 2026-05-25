"""
evaluer_dqn.py - Version simplifiée
Charge le DQN entraîné et le montre en action sans exploration.
"""

import matplotlib.pyplot as plt
import torch
from env_robot import RobotEnv
from dqn_agent import AgentDQN

# Créer l'environnement et l'agent
env = RobotEnv()
agent = AgentDQN()

# Charger le réseau entraîné
agent.reseau.load_state_dict(torch.load("dqn_modele.pth"))

# Désactiver l'exploration (pas de hasard, juste l'exploitation)
agent.epsilon = 0.0

# Lancer une démo visuelle
etat = env.reset()
plt.figure(figsize=(8, 8))

print("Démonstration du DQN entraîné...")

for t in range(200):
    action = agent.choisir_action(etat)
    etat, recompense, fini = env.step(action)
    env.afficher()
    if fini:
        if recompense >= 100:
            print(f"Cible atteinte au pas {t} !")
        else:
            print(f"Épisode terminé au pas {t} (échec).")
        break

print("Ferme la fenêtre pour quitter.")
plt.show()