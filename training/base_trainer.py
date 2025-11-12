import os
import yaml
import torch
import rlcard
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed, Logger

class BaseTrainer:
    def __init__(self, config_path='config/config.yaml'):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set up environment
        self.env = rlcard.make(
            self.config['environment']['game'],
            config={'seed': self.config['environment']['seed']}
        )
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create directories
        os.makedirs(self.config['training']['log_dir'], exist_ok=True)
        os.makedirs(self.config['training']['model_dir'], exist_ok=True)
    
    def train(self):
        raise NotImplementedError("Subclass must implement train method")
    
    def evaluate(self, agent, num_games=1000):
        """Evaluate agent against random opponent"""
        self.env.set_agents([agent, RandomAgent(num_actions=self.env.num_actions)])
        
        payoffs = []
        for _ in range(num_games):
            _, payoff = self.env.run(is_training=False)
            payoffs.append(payoff[0])
        
        return sum(payoffs) / len(payoffs)