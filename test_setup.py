import rlcard
from rlcard.agents import RandomAgent
import torch

def test_rlcard():
    print("Testing RLCard setup...")
    
    # Create environment
    env = rlcard.make('no-limit-holdem', config={'seed': 42})
    
    print(f"✓ Environment created: {env.name}")
    print(f"  Number of players: {env.num_players}")
    print(f"  State shape: {env.state_shape}")
    print(f"  Action num: {env.num_actions}")
    
    # Test with random agents
    agents = [RandomAgent(num_actions=env.num_actions) for _ in range(env.num_players)]
    env.set_agents(agents)
    
    # Run a quick game
    trajectories, payoffs = env.run(is_training=False)
    print(f"✓ Test game completed. Payoffs: {payoffs}")
    
    # Check PyTorch/CUDA
    print(f"\n✓ PyTorch version: {torch.__version__}")
    print(f"✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
    
    print("\n✅ Setup complete! Ready to start training.")

if __name__ == "__main__":
    test_rlcard()