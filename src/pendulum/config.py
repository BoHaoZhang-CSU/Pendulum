from pathlib import Path


# 当前配置文件所在的包目录，即 src/pendulum。
PACKAGE_DIR = Path(__file__).resolve().parent

# 项目根目录，即包含 src、tests 和 outputs 的 Pendulum 目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MuJoCo 倒立摆模型 XML 文件。
MODEL_PATH = PACKAGE_DIR / "models" / "pendulum.xml"

# 新的 PPO 训练结果、checkpoint 和 TensorBoard 日志保存目录。
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "pendulum_ppo"

# 用于演示的已有 checkpoint；旧训练产物仍保存在 cartpole_ppo 目录。
DEFAULT_CHECKPOINT = (
    OUTPUT_DIR
    / "20261126_223310_352dcf93"
    / "checkpoints"
    / "ppo_pendulum_400000_steps.zip"
)
# outputs\pendulum_ppo\20261126_223310_352dcf93\checkpoints\ppo_pendulum_400000_steps.zip
