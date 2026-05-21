import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================
# ACTOR
# =========================

class Actor(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(Actor, self).__init__()

        self.net = nn.Sequential(

            nn.Linear(state_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, action_dim),

            nn.Tanh()
        )

    def forward(self, state):

        return self.net(state)


# =========================
# CRITIC
# =========================

class Critic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(Critic, self).__init__()

        self.net = nn.Sequential(

            nn.Linear(
                state_dim + action_dim,
                256
            ),

            nn.ReLU(),

            nn.Linear(256, 256),

            nn.ReLU(),

            nn.Linear(256, 1)
        )

    def forward(self, state, action):

        x = torch.cat(
            [state, action],
            dim=1
        )

        return self.net(x)


# =========================
# DDPG AGENT
# =========================

class DDPGAgent:

    def __init__(self, state_dim, action_dim):

        self.actor = Actor(
            state_dim,
            action_dim
        ).to(device)

        self.actor_target = Actor(
            state_dim,
            action_dim
        ).to(device)

        self.critic = Critic(
            state_dim,
            action_dim
        ).to(device)

        self.critic_target = Critic(
            state_dim,
            action_dim
        ).to(device)

        self.actor_target.load_state_dict(
            self.actor.state_dict()
        )

        self.critic_target.load_state_dict(
            self.critic.state_dict()
        )

        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=0.001
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=0.001
        )

        self.gamma = 0.99
        self.n_step = 3

        self.tau = 0.005

        # exploration noise
        self.noise_scale = 0.15

    # =========================
    # ACTION
    # =========================

    def select_action(self, state):

        state = torch.FloatTensor(
            state
        ).unsqueeze(0).to(device)

        action = self.actor(state)

        action = action.cpu().data.numpy().flatten()

        # exploration noise
        noise = np.random.normal(

            0,
            self.noise_scale,
            size=action.shape
        )

        action = action + noise

        return np.clip(action, -1, 1)

    # =========================
    # TRAIN
    # =========================

    def train(self, replay_buffer, batch_size=64):

        if replay_buffer.size() < batch_size:
            return

        states, actions, rewards, next_states, dones = replay_buffer.sample(
            batch_size)

        states = torch.FloatTensor(states).to(device)

        actions = torch.FloatTensor(actions).to(device)

        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)

        next_states = torch.FloatTensor(next_states).to(device)

        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

        # target actions
        # =========================
        # TARGET POLICY SMOOTHING
        # =========================

        noise = (

            torch.randn_like(actions) * 0.2

        ).clamp(-0.5, 0.5).to(device)

        next_actions = self.actor_target(
            next_states
        )

        next_actions = (
            next_actions + noise
        ).clamp(-1, 1)

        # target q
        target_q = self.critic_target(
            next_states,
            next_actions
        )

        target_q = rewards + (
            1 - dones
        ) * (self.gamma ** self.n_step) * target_q

        # current q
        current_q = self.critic(
            states,
            actions
        )

        # critic loss
        critic_loss = nn.MSELoss()(
            current_q,
            target_q.detach()
        )

        self.critic_optimizer.zero_grad()

        critic_loss.backward()

        self.critic_optimizer.step()

        # actor loss
        actor_loss = -self.critic(
            states,
            self.actor(states)
        ).mean()

        self.actor_optimizer.zero_grad()

        actor_loss.backward()

        self.actor_optimizer.step()

        # soft update actor
        for param, target_param in zip(
            self.actor.parameters(),
            self.actor_target.parameters()
        ):

            target_param.data.copy_(

                self.tau * param.data +
                (1 - self.tau) * target_param.data
            )

        # soft update critic
        for param, target_param in zip(
            self.critic.parameters(),
            self.critic_target.parameters()
        ):

            target_param.data.copy_(

                self.tau * param.data +
                (1 - self.tau) * target_param.data
            )
