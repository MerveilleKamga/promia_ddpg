from env import GridEnvironment
from ddpg import DDPGAgent
from replay_buffer import ReplayBuffer

import numpy as np
import matplotlib.pyplot as plt
import torch
import os
import time
import matplotlib.pyplot as plt


# =========================
# DOSSIERS
# =========================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# =========================
# ENV
# =========================

env = GridEnvironment()

state_dim = 12
action_dim = 2

agent = DDPGAgent(
    state_dim,
    action_dim
)

buffer = ReplayBuffer()


# =========================
# PARAMETRES
# =========================

episodes = 500

max_steps = 200

episode_rewards = []

success_history = []

success_count = 0


# =========================
# EXPLORATION
# =========================

epsilon = 1.0

# plus lent
epsilon_decay = 0.995

# beaucoup plus faible
epsilon_min = 0.01

# exploration noise dynamique
noise_std = 0.6

noise_decay = 0.995

noise_min = 0.05


# =========================
# TRAIN
# =========================

for episode in range(episodes):

    state = env.reset()

    total_reward = 0

    done = False

    for step in range(max_steps):

        # render seulement parfois
        if episode % 50 == 0:

            env.render()

        # exploration
        if np.random.rand() < epsilon:

            action = np.random.uniform(
                -1,
                1,
                size=2
            )

        else:

            action = agent.select_action(state)

        # bruit très réduit
        noise = np.random.normal(
            0,
            noise_std,
            size=2
        )

        action = action + noise

        # env
        next_state, reward, done = env.step(action)
        # =========================
        # VISUAL SUCCESS PAUSE
        # =========================

        if env.goal_reached:

            print("GOAL REACHED!")

            # afficher quelques secondes
            start = time.time()

            while time.time() - start < 2:

                env.render()

                time.sleep(0.02)

        # replay
        buffer.add(
            state,
            action,
            reward,
            next_state,
            done
        )

        # train
        agent.train(buffer)

        state = next_state

        total_reward += reward

        if done:

            break

    # succès réel
    success = 0

    if env.goal_reached:

        success = 1

        success_count += 1

        print(
            f"SUCCESS EPISODE {episode+1}"
        )

    success_history.append(success)
    # =========================
    # CURRENT SUCCESS RATE
    # =========================

    success_rate = (

        np.mean(success_history[-50:])

    ) * 100

    # réduction exploration
    epsilon = max(
        epsilon * epsilon_decay,
        epsilon_min
    )

    noise_std = max(
        noise_std * noise_decay,
        noise_min
    )

    episode_rewards.append(total_reward)
    # =========================
    # NOISE DECAY
    # =========================

    agent.noise_scale *= 0.999

    agent.noise_scale = max(

        0.05,

        agent.noise_scale
    )

    # =========================
    # SAVE BEST MODEL
    # =========================

    if success_rate >= 20:

        torch.save(

            agent.actor.state_dict(),

            "models/best_actor.pth"
        )

        print("BEST MODEL SAVED")

    print(

        f"Episode {episode+1} | "

        f"Reward: {total_reward:.2f} | "

        f"Epsilon: {epsilon:.3f} | "
        f"Noise: {noise_std:.3f}"
    )


# =========================
# SAVE
# =========================

torch.save(
    agent.actor.state_dict(),
    "models/actor.pth"
)

torch.save(
    agent.critic.state_dict(),
    "models/critic.pth"
)


# =========================
# SMOOTH REWARDS
# =========================

window = 20

smoothed_rewards = []

for i in range(len(episode_rewards)):

    start = max(0, i - window)

    smoothed_rewards.append(

        np.mean(
            episode_rewards[start:i+1]
        )
    )


# =========================
# SUCCESS RATE CURVE
# =========================

success_curve = []

for i in range(len(success_history)):

    start = max(0, i - 50)

    success_curve.append(

        np.mean(
            success_history[start:i+1]
        ) * 100
    )


# =========================
# PLOT REWARDS
# =========================

plt.figure(figsize=(12, 6))

plt.plot(
    episode_rewards,
    alpha=0.3,
    label="Raw Rewards"
)

plt.plot(
    smoothed_rewards,
    linewidth=2,
    label="Smoothed Rewards"
)

plt.xlabel("Episodes")
plt.ylabel("Reward")

plt.title("DDPG Reward Curve")

plt.legend()

plt.savefig(
    "results/rewards.png"
)

plt.show()


# =========================
# PLOT SUCCESS RATE
# =========================

plt.figure(figsize=(12, 6))

plt.plot(success_curve)

plt.xlabel("Episodes")

plt.ylabel("Success Rate (%)")

plt.title("DDPG Success Rate")

plt.savefig(
    "results/success_rate.png"
)

plt.show()


# =========================
# RESULTS
# =========================

success_rate = (
    success_count / episodes
) * 100


print("\n========== RESULTATS ==========")

print(
    f"Taux succès : "
    f"{success_rate:.2f}%"
)

print(
    f"Nombre succès : "
    f"{success_count}"
)

print(
    f"Meilleur reward : "
    f"{max(episode_rewards):.2f}"
)

print(
    f"Reward moyen : "
    f"{np.mean(episode_rewards):.2f}"
)
