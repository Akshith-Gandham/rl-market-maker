import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.train_ppo import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO market-making agent")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(config_path=args.config)
