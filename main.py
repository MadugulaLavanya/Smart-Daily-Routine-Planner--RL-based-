from environment import RoutineEnv
from agent import QLearningAgent
import numpy as np

def train_agent(episodes=5000):
    env = RoutineEnv()
    # Initialize agent with learning parameters
    agent = QLearningAgent(env.n_states, env.n_actions, learning_rate=0.1, discount_factor=0.9, epsilon=0.1)
    
    print(f"🤖 Training RL Agent for {episodes} episodes...")
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            
    print("✅ Training complete! The agent has mastered the routine.")
    return agent, env

def display_optimal_routine(agent, env):
    print("\n" + "="*40)
    print("🎯 PURE RL RESULT: OPTIMIZED ROUTINE")
    print("="*40)
    
    state = env.reset()
    done = False
    total_reward = 0
    
    while not done:
        # Exploit mode (choose BEST learned action)
        q_values = [agent.get_q(state, a) for a in range(env.n_actions)]
        action_idx = np.argmax(q_values)
        
        current_state_name = env.states[state[0]]
        action_name = env.actions[action_idx]
        
        next_state, reward, done = env.step(action_idx)
        total_reward += reward
        
        print(f"{current_state_name:10} -> {action_name}")
        state = next_state
    
    print("-"*40)
    print(f"Final Reward Score: {total_reward}")
    print("="*40)

if __name__ == "__main__":
    # The entire process is handled by the RL Agent
    trained_agent, env = train_agent(episodes=5000)
    display_optimal_routine(trained_agent, env)
    
    print("\n🧠 RL Brain (Q-Table Sample):")
    print("The agent now knows exactly which activity gives the highest reward.")
    # Show values for initial state (Index 0, no history)
    initial_state = (0, 0, 0, 0)
    q_vals = [trained_agent.get_q(initial_state, a) for a in range(env.n_actions)]
    print(f"Morning Stats: Study:{q_vals[0]:.2f}, Exercise:{q_vals[1]:.2f}, Rest:{q_vals[2]:.2f}")
