import random
import numpy as np
from collections import deque


class ReplayBuffer:

    def __init__(

        self,

        capacity=100000,

        n_step=3,

        gamma=0.99
    ):

        self.buffer = deque(
            maxlen=capacity
        )

        # multi-step
        self.n_step = n_step

        self.gamma = gamma

        self.n_step_buffer = deque(
            maxlen=n_step
        )

    # =========================
    # CALCUL N-STEP
    # =========================

    def get_n_step_info(self):

        reward, next_state, done = self.n_step_buffer[-1][2:]

        # backward accumulation
        for transition in reversed(
            list(self.n_step_buffer)[:-1]
        ):

            r, n_s, d = transition[2:]

            reward = r + self.gamma * reward * (1 - d)

            if d:

                next_state = n_s
                done = d

        state, action = self.n_step_buffer[0][:2]

        return (
            state,
            action,
            reward,
            next_state,
            done
        )

    # =========================
    # ADD
    # =========================

    def add(

        self,

        state,
        action,
        reward,
        next_state,
        done
    ):

        transition = (

            state,
            action,
            reward,
            next_state,
            done
        )

        self.n_step_buffer.append(
            transition
        )

        # attendre buffer rempli
        if len(self.n_step_buffer) < self.n_step:

            return

        # construire transition n-step
        state, action, reward, next_state, done = self.get_n_step_info()

        self.buffer.append(

            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    # =========================
    # SAMPLE
    # =========================

    def sample(self, batch_size):

        batch = random.sample(
            self.buffer,
            batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        return (

            np.array(states),

            np.array(actions),

            np.array(rewards),

            np.array(next_states),

            np.array(dones)
        )

    # =========================
    # SIZE
    # =========================

    def size(self):

        return len(self.buffer)