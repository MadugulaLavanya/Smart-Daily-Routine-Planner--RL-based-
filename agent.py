import numpy as np
import random

class QLearningAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.1, discount_factor=0.9, epsilon=0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        
        # Use a dictionary for Q-table to handle complex states (tuples)
        self.q_table = {}

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        else:
            q_values = [self.get_q(state, a) for a in range(self.n_actions)]
            max_q = max(q_values)
            # Handle multiple actions with same max Q-value
            count = q_values.count(max_q)
            if count > 1:
                best_actions = [i for i in range(self.n_actions) if q_values[i] == max_q]
                return random.choice(best_actions)
            return np.argmax(q_values)

    def learn(self, state, action, reward, next_state, done):
        predict = self.get_q(state, action)
        if done:
            target = reward
        else:
            next_q_values = [self.get_q(next_state, a) for a in range(self.n_actions)]
            target = reward + self.gamma * max(next_q_values)
            
        self.q_table[(state, action)] = predict + self.lr * (target - predict)
