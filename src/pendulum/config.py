from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PACKAGE_DIR / "models" / "pendulum.xml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "pendulum_ppo"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "cartpole_ppo"
    / "20261115_180034_abbc7c08"
    / "checkpoints"
    / "ppo_cartpole_500000_steps.zip"
)
