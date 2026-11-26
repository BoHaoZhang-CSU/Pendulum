"""Use MuJoCo's managed viewer to display the rotary pendulum."""

import mujoco
import mujoco.viewer

from .config import MODEL_PATH


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print("模型已加载：MuJoCo 托管仿真与窗口刷新。")
    print("按 ] 切换到模型固定相机，按 Esc 返回自由相机。")


    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
