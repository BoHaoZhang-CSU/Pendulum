"""Use MuJoCo's managed viewer to display the rotary pendulum."""

import mujoco
import mujoco.viewer

from .config import MODEL_PATH


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    print("模型已加载：MuJoCo 托管仿真与窗口刷新。")
    print("关闭 MuJoCo 窗口即可结束程序。")

    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
