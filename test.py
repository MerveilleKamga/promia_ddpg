from env import GridEnvironment
from ddpg import DDPGAgent

import torch
import time


env = GridEnvironment()

state_dim = 12
action_dim = 2

agent = DDPGAgent(
    state_dim,
    action_dim
)

agent.actor.load_state_dict(
    torch.load(
        "models/best_actor.pth"
    )
)

agent.actor.eval()

episodes = 3

for episode in range(episodes):

    state = env.reset()

    done = False

    total_reward = 0

    print(f"\nTEST {episode+1}")

    while not done:

        env.render()

        action = agent.select_action(state)

        next_state, reward, done = env.step(action)

        state = next_state

        total_reward += reward

        time.sleep(0.08)

    env.render()

    print(f"Reward: {total_reward}")

    if env.goal_reached:

        print("OBJECTIF ATTEINT")

    else:

        print("ECHEC")

    print("Pause 5 secondes...")

    start = time.time()

    while time.time() - start < 5:

        env.render()

        time.sleep(0.05)
