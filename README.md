# 旋转倒立摆

使用 MuJoCo 模拟旋转倒立摆，中心电机驱动水平臂，摆杆关节被动转动。

## 文件组织

- `src/pendulum/`：项目 Python 包及命令入口。
- `src/pendulum/models/pendulum.xml`：倒立摆 MuJoCo 模型。
- `tests/`：自动化测试。
- 旧模型和 checkpoint 保留在 `outputs/cartpole_ppo`；新训练结果保存在 `outputs/pendulum_ppo`。

## 运行

在项目根目录安装依赖并以可编辑模式安装项目：

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

使用模块方式运行脚本：

```powershell
python -m pendulum.show_pendulum_managed
python -m pendulum.show_pendulum_ppo
python -m pendulum.train_pendulum
python -m tensorboard.main --logdir outputs/pendulum_ppo
```

`show_pendulum_managed` 使用 MuJoCo 托管 Viewer；`show_pendulum` 使用被动 Viewer，并由脚本控制相机、坐标轴和仿真步进。其他入口包括 `python -m pendulum.show_pendulum`、`python -m pendulum.show_pendulum_pid` 和 `python -m pendulum.pendulum_env_gpu`。修改 `src/pendulum/show_pendulum_ppo.py` 中的 `MODEL_PATH` 可选择要观看的 checkpoint。

GPU 示例还需兼容本机 CUDA 的 `warp-lang` 和 `mujoco-warp`；GPU 训练没有在此示例中实现。若要使用 GPU 版 PyTorch，请按 PyTorch 官方说明安装适合本机 CUDA 的版本。
