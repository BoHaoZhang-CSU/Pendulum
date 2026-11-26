# 旋转倒立摆

使用 MuJoCo 模拟旋转倒立摆：中心电机驱动水平臂，摆杆通过被动关节连接。

## 项目结构

- `src/pendulum/pendulum_env.py`：Gymnasium 环境，供 Stable-Baselines3 PPO 使用。
- `src/pendulum/show_pendulum.py`：无策略展示，使用 MuJoCo 托管 Viewer。
- `src/pendulum/show_pendulum_ppo.py`：观看 PPO 策略，回合结束后自动重置并显示奖励。
- `src/pendulum/train_pendulum.py`：PPO 训练入口。
- `src/pendulum/models/pendulum.xml`：MuJoCo 模型，包含可切换的固定相机。
- `src/pendulum/config.py`：模型、训练输出和默认 checkpoint 路径。

旧模型和 checkpoint 保留在 `outputs/cartpole_ppo`；新训练结果保存在 `outputs/pendulum_ppo`。

## 环境安装

在项目根目录运行以下 PowerShell 命令：

```powershell
uv venv --python 3.11
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip install -e .
```

在 VS Code 中选择项目的 `.venv\Scripts\python.exe` 作为 Python 解释器。

## 运行

```powershell
# 无策略仿真展示
python -m pendulum.show_pendulum

# 观看 PPO 策略
python -m pendulum.show_pendulum_ppo

# 开始训练（共 100 万步）
python -m pendulum.train_pendulum

# 查看 TensorBoard
python -m tensorboard.main --logdir outputs/pendulum_ppo
```

无策略展示使用 MuJoCo 托管 Viewer；按 `]` 切换到 XML 中定义的固定相机，按 `Esc` 返回自由相机。PPO 查看器使用被动 Viewer，以便运行策略、按回合重置环境并打印回合奖励。默认 checkpoint 路径定义在 `src/pendulum/config.py`。
