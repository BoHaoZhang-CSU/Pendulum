# 旋转倒立摆

使用 MuJoCo 模拟旋转倒立摆，中心电机驱动水平臂，摆杆关节被动转动。

## 文件组织

- `src/cartpole/`：项目 Python 包及命令入口。
- `src/cartpole/models/cartpole.xml`：倒立摆 MuJoCo 模型。
- `tests/`：自动化测试。
- `outputs/cartpole_ppo`：已有模型、checkpoint 和 TensorBoard 日志。

## 运行

在项目根目录安装依赖并以可编辑模式安装项目：

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

使用模块方式运行脚本：

```powershell
python -m cartpole.show_cartpole_ppo
python -m cartpole.train_cartpole
python -m tensorboard.main --logdir outputs/cartpole_ppo
```

其他入口包括 `python -m cartpole.show_cartpole`、`python -m cartpole.run_cartpole_pid` 和 `python -m cartpole.cartpole_env_gpu`。修改 `src/cartpole/show_cartpole_ppo.py` 中的 `MODEL_PATH` 可选择要观看的 checkpoint。

GPU 示例还需兼容本机 CUDA 的 `warp-lang` 和 `mujoco-warp`；GPU 训练没有在此示例中实现。若要使用 GPU 版 PyTorch，请按 PyTorch 官方说明安装适合本机 CUDA 的版本。
