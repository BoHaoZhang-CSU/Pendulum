# 旋转倒立摆

这是一个用 MuJoCo 模拟旋转倒立摆的入门项目。

## 1. 安装 uv

在 PowerShell 中运行以下命令安装 uv：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安装后检查：

```powershell
uv --version
```

如果提示找不到 `uv`，关闭并重新打开 PowerShell 再试。

## 2. 创建 Python 环境并安装项目

打开 PowerShell，先进入项目根目录（包含 `pyproject.toml` 的目录），然后逐条运行：

```powershell
uv venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe -e .
```

依赖和项目会安装到当前项目的 `.venv` 虚拟环境中。

## 3. 运行仿真并查看效果

运行无策略仿真：

```powershell
.\.venv\Scripts\python.exe -m pendulum.show_pendulum
```

MuJoCo 窗口打开后，按 `]` 切换到模型里的固定相机，按 `Esc` 返回自由视角；关闭窗口即可结束。

## 4. 训练 PPO 并查看 TensorBoard

开始训练（共 100 万步，可能需要较长时间）：

```powershell
.\.venv\Scripts\python.exe -m pendulum.train_pendulum
```

训练完成后，终端会显示模型保存路径。新训练结果和日志位于 `outputs\pendulum_ppo`。

另开一个 PowerShell 窗口，在项目根目录运行 TensorBoard：

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs\pendulum_ppo
```

然后用浏览器打开 <http://localhost:6006>。

## 观看已训练的 PPO 模型

```powershell
.\.venv\Scripts\python.exe -m pendulum.show_pendulum_ppo
```

此命令需要已有的模型文件。模型路径由 `src\pendulum\config.py` 中的 `DEFAULT_CHECKPOINT` 指定；如果文件不存在，把它改成训练完成时终端显示的 `ppo_pendulum.zip` 路径，再运行命令。

## 在 VS Code 中运行

1. 按 `Ctrl+Shift+P`，选择 **Python: Select Interpreter**。
2. 选择项目里的 `.venv\Scripts\python.exe`。
3. 打开“运行和调试”，选择无策略仿真、PPO 演示或 PPO 训练，然后按 `F5`。
