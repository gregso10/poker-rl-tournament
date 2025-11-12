"""Quick verification that everything works"""
import rlcard
from rlcard.agents import RandomAgent

# Create environment
env = rlcard.make('no-limit-holdem')

# Create random agents
agents = [RandomAgent(num_actions=env.num_actions) for _ in range(2)]
env.set_agents(agents)

# Play 10 games
print("Playing 10 test games...")
for i in range(10):
    _, payoffs = env.run(is_training=False)
    print(f"Game {i+1}: Player 0: {payoffs[0]:.2f}, Player 1: {payoffs[1]:.2f}")

print("\n✅ Environment ready for training!")