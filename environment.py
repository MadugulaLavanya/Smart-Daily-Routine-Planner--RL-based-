import numpy as np

class RoutineEnv:
    def __init__(self):
        # States: 0: Morning, 1: Afternoon, 2: Evening
        self.states = ["Morning", "Afternoon", "Evening"]
        self.n_states = len(self.states)
        
        # Actions: 0: Study, 1: Exercise, 2: Rest
        self.actions = ["Study", "Exercise", "Rest"]
        self.n_actions = len(self.actions)
        
        self.current_state_idx = 0
        self.history = []

    def reset(self):
        self.current_state_idx = 0
        self.history = []
        return self._get_state()

    def _get_state(self):
        # State: (slot_index, has_study, has_exercise, has_rest)
        has_study = 1 if "Study" in self.history else 0
        has_exercise = 1 if "Exercise" in self.history else 0
        has_rest = 1 if "Rest" in self.history else 0
        return (self.current_state_idx, has_study, has_exercise, has_rest)

    def step(self, action_idx):
        action = self.actions[action_idx]
        state_idx = self.current_state_idx
        
        self.history.append(action)
        reward = self._get_reward(self.states[state_idx], action)
        
        self.current_state_idx += 1
        done = self.current_state_idx >= self.n_states
        
        if done:
            # Check for "Balanced Day" bonus (+5)
            unique_activities = set(self.history)
            if len(unique_activities) == 3:
                reward += 5
        
        return self._get_state(), reward, done

    def _get_reward(self, state, action):
        reward = 0
        
        # BRD Rule: +10 for productive activity (Study in morning)
        if state == "Morning" and action == "Study":
            reward += 10
        
        # BRD Rule: -5 for too much rest (if rest is chosen more than once)
        if action == "Rest" and self.history.count("Rest") > 1:
            reward -= 5
            
        return reward
