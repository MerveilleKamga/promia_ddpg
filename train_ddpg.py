"""
train_ddpg.py
Entraînement du DDPG amélioré.
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import torch
from env_robot_continu import RobotEnvContinu
from ddpg_agent import AgentDDPG

NB_EPISODES = 500
GRAINE = 42

np.random.seed(GRAINE)
random.seed(GRAINE)
torch.manual_seed(GRAINE)

env = RobotEnvContinu()
agent = AgentDDPG()

recompenses = []
succes = []
pas_list = []

print("Entraînement DDPG...")
print("-" * 50)

for episode in range(NB_EPISODES):
    etat = env.reset()
    r_total = 0
    pas = 0
    s = 0

    while True:
        action = agent.choisir_action(etat)
        etat_suiv, r, fini = env.step(action)
        agent.memoriser(etat, action, r, etat_suiv, fini)
        agent.apprendre()
        etat = etat_suiv
        r_total += r
        pas += 1
        if fini:
            if r >= 100:
                s = 1
            break

    agent.reduire_exploration()
    recompenses.append(r_total)
    succes.append(s)
    pas_list.append(pas)

    if (episode + 1) % 10 == 0:
        moy_r = np.mean(recompenses[-10:])
        taux = np.mean(succes[-10:]) * 100
        print(f"Épisode {episode+1:3d} | R moy : {moy_r:6.1f} | "
              f"Succès : {taux:5.1f}% | Bruit : {agent.bruit:.3f}")

print("-" * 50)
print("Entraînement terminé.")

agent.sauvegarder("ddpg_modele.pth")
np.save("ddpg_recompenses.npy", np.array(recompenses))
np.save("ddpg_succes.npy", np.array(succes))
np.save("ddpg_pas.npy", np.array(pas_list))
print("Modèle et courbes sauvegardés.")