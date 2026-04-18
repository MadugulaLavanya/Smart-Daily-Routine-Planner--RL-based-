# 🧠 Smart Daily Routine Planner (RL-based)

This project uses **Reinforcement Learning (Q-learning)** to automatically generate an optimized daily routine based on productivity and balance.

## 🚀 Features
- **RL-Driven**: Learns the best activities for each time slot (Morning, Afternoon, Evening).
- **Reward System**:
  - `+10`: Study in the Morning.
  - `+5`: Balanced Day (includes Study, Exercise, and Rest).
  - `-5`: Penalty for excessive rest.
- **Dynamic Learning**: Improves the schedule over thousands of simulated days.

## 🛠️ Technology Stack
- **Python 3**
- **NumPy**

## 🏃 How to Run
1. Ensure you have Python installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the planner:
   ```bash
   python main.py
   ```

## 📂 Project Structure
- `environment.py`: Defines the routine slots, activities, and rewards.
- `agent.py`: Implementation of the Q-Learning algorithm.
- `main.py`: Entry point for training and displaying the routine.
